"""Summarize paired rounds and engine-labelled attack opportunities."""

import json
from statistics import mean, median

from .evaluate import CONTROL, OUT, SEEDS


def read(path):
    return json.loads(path.read_text())


def main():
    audit = read(OUT / "audit.json")
    latency = read(OUT / "latency.json")
    metrics = {}
    all_rows = {}
    for n in (12, 24, 48):
        rows = [
            read(
                CONTROL / f"w1024d6_{seed}.json"
                if n == 12
                else OUT / f"r{n}_{seed}.json"
            )
            for seed in SEEDS
        ]
        assert [r["seed"] for r in rows] == list(SEEDS)
        all_rows[n] = rows
        forks = [case["budgets"][str(n)] for case in audit]
        total = lambda key, rows=rows: sum(r[key] for r in rows)
        metrics[n] = {
            "score": mean(r["score"] for r in rows),
            "rank": mean(r["rank"] for r in rows),
            "median_score": median(r["score"] for r in rows),
            "wins": total("won"),
            "kills": total("kills"),
            "losses": total("losses"),
            "picked": total("picked_coins"),
            "delivered": total("delivered_coins"),
            "attacks": total("attacks"),
            "wipes": total("squad_wipes"),
            "expeditions": total("expeditions"),
            "turn_ms": mean(r["turn_ms"] for r in rows),
            "p95_ms_server_replay": latency["p95_ms"][str(n)],
            "p95_ms_full_games": [r["turn_ms_p95"] for r in rows],
            "scenes": len(forks),
            "scenes_offered": sum(r["profitable"] > 0 for r in forks),
            "scenes_survived": sum(r["surviving_profitable"] > 0 for r in forks),
            "scenes_best_before_guard": sum(
                r["top_before_guard_profitable"] for r in forks
            ),
            "profitable_plans": sum(r["profitable"] for r in forks),
            "scenes_selected": sum(r["selected_profitable"] for r in forks),
            "gained_vs12": sum(
                r["profitable"] > 0 and not c["budgets"]["12"]["profitable"]
                for r, c in zip(forks, audit)
            ),
            "lost_vs12": sum(
                not r["profitable"] and c["budgets"]["12"]["profitable"] > 0
                for r, c in zip(forks, audit)
            ),
        }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = [
        "# Число корневых планов при ширине 1024 и глубине 6",
        "",
        "Четыре одинаковых больших карты, 25 команд, 900 ходов. Контроль с 12 планами взят из 045. Для 24 и 48 использованы те же сиды, идентификаторы команд и раундов, соперники, веса и публичное наблюдение. Число планов задаёт верхнюю границу, фильтр повторных посещений может сократить набор.",
        "",
        "| Карта | Очки 12 / 24 / 48 | Место 12 / 24 / 48 |",
        "|---|---|---|",
    ]
    for i, seed in enumerate(SEEDS):
        values = lambda key, i=i: " / ".join(
            str(all_rows[n][i][key]) for n in (12, 24, 48)
        )
        report.append(f"| {seed} | {values('score')} | {values('rank')} |")
    report.extend(
        [
            "",
            "| Корни | Очки | Место | Убийства / потери | Доставлено / поднято | p95 решения, мс |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for n, m in metrics.items():
        report.append(
            f"| {n} | {m['score']:.2f} | {m['rank']:.2f} | {m['kills']} / {m['losses']} | {m['delivered']} / {m['picked']} | {m['p95_ms_server_replay']:.1f} |"
        )
    report.extend(
        [
            "",
            "p95 замерен на одинаковых 90 последовательных серверных наблюдениях после 10 ходов прогрева, с чередованием порядка вариантов. Время включает подготовку планов, модель и поиск, с синхронизацией CUDA. Отдельные p95 полных локальных игр записаны в metrics.json.",
            "",
            "На процедурных боевых и спорных позициях все варианты оценивались из одного состояния. Каждая отличающаяся команда разыграна на шесть ходов с одинаковыми ответами на первом ходу и эвристиками в продолжении. Выгодной считается атака, превысившая лучший вариант без атаки из объединения трёх наборов и ожидания более чем на 0,05 по дисконтированной событийной награде 042. Одна позиция может содержать несколько выгодных планов.",
            "",
            "| Корни | Сцен | Выгодных планов | Есть выгодная атака, сцен | Осталась на глубине 6 | Лучшая до защитного фильтра | Выбрана, сцен | Новые / потерянные сцены против 12 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for n, m in metrics.items():
        report.append(
            f"| {n} | {m['scenes']} | {m['profitable_plans']} | {m['scenes_offered']} | {m['scenes_survived']} | {m['scenes_best_before_guard']} | {m['scenes_selected']} | {m['gained_vs12']} / {m['lost_vs12']} |"
        )
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
