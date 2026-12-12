"""Aggregate full rounds, attack labels and end-to-end CUDA latency."""

import json
from statistics import mean, median

from .evaluate import CONFIGS, OUT, SEEDS


def read(path):
    return json.loads(path.read_text())


def main():
    audit = read(OUT / "audit.json")
    latency = read(OUT / "latency.json")["p95_ms"]
    rows = {}
    summary = {}
    for name in CONFIGS:
        games = [read(OUT / f"{name}_{seed}.json") for seed in SEEDS]
        assert [g["seed"] for g in games] == list(SEEDS)
        rows[name] = games
        cases = [c["budgets"][name] for c in audit]
        misses = [c["budgets"][name] for c in audit if c["previously_pruned"]]
        summary[name] = dict(
            avg_score=mean(g["score"] for g in games),
            avg_rank=mean(g["rank"] for g in games),
            median_score=median(g["score"] for g in games),
            win_rate=mean(g["won"] for g in games),
            **{
                k: sum(g[k] for g in games)
                for k in (
                    "kills",
                    "losses",
                    "expeditions",
                    "picked_coins",
                    "delivered_coins",
                    "squad_wipes",
                )
            },
            turn_ms=mean(g["turn_ms"] for g in games),
            p95_ms=latency[name],
            offered=sum(bool(c["profitable"]) for c in cases),
            survived=sum(bool(c["surviving_profitable"]) for c in cases),
            selected=sum(c["selected_profitable"] for c in cases),
            historical_survivals=sum(c["historical_survived"] for c in misses),
            historical_selections=sum(c["historical_selected"] for c in misses),
        )
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    report = [
        "# Лимиты совместного поиска",
        "",
        "Пять конфигураций на четырёх свежих картах. В каждой игре 25 команд и 900 ходов. Внутри карты совпадают генератор, соперники, идентификаторы команд, веса и публичное наблюдение. Глубина поиска во всех случаях равна шести. Вариант reserve при первых четырёх отборах оставляет одно продолжение каждого корневого плана с допустимой атакой, остальные места занимает общий рейтинг.",
        "",
        "| Начальные планы × ширина | Средние очки | Место | Убийства / потери | Доставлено / поднято | p95 решения, мс |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in summary.items():
        report.append(
            f"| {name} | {m['avg_score']:.2f} | {m['avg_rank']:.2f} | {m['kills']} / {m['losses']} | {m['delivered_coins']} / {m['picked_coins']} | {m['p95_ms']:.1f} |"
        )
    report.extend(
        [
            "",
            "p95 вычислен на 90 записанных серверных ходах после 10 ходов прогрева, с чередованием конфигураций и синхронизацией CUDA.",
            "",
            "| Сид | " + " | ".join(CONFIGS) + " |",
            "|---|" + "---:|" * len(CONFIGS),
        ]
    )
    for i, seed in enumerate(SEEDS):
        report.append(
            f"| {seed} | "
            + " | ".join(str(group[i]["score"]) for group in rows.values())
            + " |"
        )
    report.extend(
        [
            "",
            "## Где теряются атаки",
            "",
            "На 17 прежних позициях каждая команда оценивалась по шести ходам движка. Выгодной считали атаку с событийной наградой выше лучшего плана без атаки более чем на 0,05. Порог общий по всей расширенной группе кандидатов. Отдельно проверены пять прежних пропусков с зафиксированным порогом 046. Для пяти позиций измеряется восстановление любой выгодной по прежнему порогу атаки, включая новые планы.",
            "",
            "| Конфигурация | Предложена / сохранилась / выбрана, из 17 | Сохранилась / выбрана, из прежних 5 |",
            "|---|---:|---:|",
        ]
    )
    for name, m in summary.items():
        report.append(
            f"| {name} | {m['offered']} / {m['survived']} / {m['selected']} | {m['historical_survivals']} / {m['historical_selections']} |"
        )
    (OUT / "report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
