"""Post-Game Deep Log Analyzer: automatically parses live .jsonl logs after every round,
computes waste/combat/map/death metrics, identifies concrete Growth Points, and writes docs/post_game_<round>.md.
"""
from __future__ import annotations
import collections
import datetime
import json
import math
import pathlib
import sys
from typing import List, Optional
import numpy as np

ROOT = pathlib.Path("/home/ivan/projects/gt")
DOCS_DIR = ROOT / "docs"
STATE_DIR = ROOT / "vis" / "state"


def analyze_live_logs(round_name: str, log_paths: Optional[List[pathlib.Path]] = None) -> dict:
    log_dir = ROOT / "experiments" / "live_logs"
    if log_paths is None:
        log_paths = sorted(log_dir.glob(f"{round_name}_*.jsonl"))
    if not log_paths:
        return {"ok": False, "reason": f"No logs found for {round_name}"}

    turns = []
    cells, walls, coins, cheese, bags = set(), set(), set(), set(), set()
    equip_seen = {k: set() for k in ("boots", "belts", "armors", "caps")}
    move_reasons = collections.Counter()
    actions = collections.Counter()
    trap_events = collections.Counter()
    enemies_seen = set()
    think_times = []
    move_http_codes = collections.Counter()
    dash_opportunities = 0
    dashes_taken = 0
    total_steps_req = 0
    total_steps_done = 0
    coins_held_peak = 0
    equip_worn_peak = {k: 0 for k in ("boots", "belt", "armor", "cap")}
    spawn_blocked_pts = set()
    mice_alive_series = []
    accepted_recalls = {}

    for fp in log_paths:
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("_type") != "turn":
                continue
            obs = row.get("obs") or {}
            tno = int(obs.get("turnNo", 0))
            turns.append(tno)
            if "think_ms" in row:
                think_times.append(float(row["think_ms"]))
            if "move_http" in row:
                move_http_codes[int(row["move_http"])] += 1

            mice = obs.get("mice") or []
            response = row.get("move_resp") or {}
            if ((row.get("cmd") or {}).get("recall") and row.get("move_http") == 200
                    and response.get("code") == 0 and not response.get("errors")):
                accepted_recalls[tno] = dict(turn=tno, mice=len(mice),
                                             coins=sum(m.get("pocket", {}).get("coins", 0) for m in mice))
            mice_alive_series.append((tno, len(mice)))
            for m in mice:
                coins_held_peak = max(coins_held_peak, int((m.get("pocket") or {}).get("coins", 0)))
                eq = m.get("equipment") or {}
                for k in equip_worn_peak:
                    equip_worn_peak[k] = max(equip_worn_peak[k], int(eq.get(k, 0)))

            for c in obs.get("cells") or []:
                cells.add((int(c[0]), int(c[1])))
            for w in obs.get("walls") or []:
                walls.add((int(w[0]), int(w[1])))
            for c in obs.get("coins") or []:
                coins.add((int(c[0]), int(c[1])))
            for c in obs.get("cheese") or []:
                cheese.add((int(c[0]), int(c[1])))
            for b in obs.get("bags") or []:
                if isinstance(b, dict) and b.get("position"):
                    bags.add((int(b["position"][0]), int(b["position"][1])))
            for k in equip_seen:
                for it in obs.get(k) or []:
                    equip_seen[k].add((int(it[0]), int(it[1])))
            for te in obs.get("trapEvents") or []:
                trap_events[te.get("type", "unknown")] += 1

            # Combat opportunity check: visible enemies with immunity==0 within Manhattan <= 10 of a ready mouse
            ready_mice = [m for m in mice if int(m.get("dashCooldown", 0)) == 0]
            for em in obs.get("enemy") or []:
                enemies_seen.add(str(em["id"]))
                if int(em.get("immunityTurns", 0)) == 0:
                    ex, ey = int(em["position"][0]), int(em["position"][1])
                    sb = set(em.get("seenBy") or [])
                    if any(
                        m["id"] in sb and abs(int(m["position"][0]) - ex) + abs(int(m["position"][1]) - ey) <= 10
                        for m in ready_mice
                    ):
                        dash_opportunities += 1

            for mv in obs.get("moves") or []:
                act = mv.get("action") or "none"
                actions[act] += 1
                if act == "dash":
                    dashes_taken += 1
                reason = mv.get("reason") or "ok"
                move_reasons[reason] += 1
                total_steps_req += int(mv.get("requested", 0))
                total_steps_done += int(mv.get("steps", 0))
                if reason == "spawn" and mv.get("position"):
                    spawn_blocked_pts.add((int(mv["position"][0]), int(mv["position"][1])))

    n_turns = len(turns)
    step_eff = (100.0 * total_steps_done / max(1, total_steps_req))
    p50_ms = float(np.median(think_times)) if think_times else 0.0
    p95_ms = float(np.percentile(think_times, 95)) if think_times else 0.0
    max_ms = float(max(think_times)) if think_times else 0.0

    # Bounding box & corridor geometry
    all_pts = cells | walls
    xs = [p[0] for p in all_pts] if all_pts else [0]
    ys = [p[1] for p in all_pts] if all_pts else [0]
    bbox = {"x_min": min(xs), "x_max": max(xs), "y_min": min(ys), "y_max": max(ys)}

    # Automatic Growth Points diagnosis!
    growth_points: List[str] = []
    tot_mv = sum(move_reasons.values())
    coll_pct = 100.0 * move_reasons["collision"] / max(1, tot_mv)
    spawn_pct = 100.0 * move_reasons["spawn"] / max(1, tot_mv)
    wall_pct = 100.0 * move_reasons["wall"] / max(1, tot_mv)

    if coll_pct > 10.0:
        growth_points.append(
            f"[HIGH] Высокий % коллизий ({coll_pct:.1f}%, {move_reasons['collision']} шт.) — усилить MAPF-разведение конечных клеток, приоритет прохода и временный бан AFK-клеток."
        )
    if spawn_pct > 3.0:
        growth_points.append(
            f"[HIGH] Потери на чужих спавнах ({spawn_pct:.1f}%, {move_reasons['spawn']} шт.) — расширять запрет чужого спавна сразу на прилегающий 3x3 карман за входом."
        )
    if wall_pct > 5.0:
        growth_points.append(
            f"[MED] Обрезки об стены ({wall_pct:.1f}%, {move_reasons['wall']} шт.) — проверять видимость неизвестных клеток перед рывком/полным шагом."
        )
    if dash_opportunities > 10 and dashes_taken < dash_opportunities * 0.12:
        growth_points.append(
            f"[HIGH] Упущенные боевые окна: {dash_opportunities} врагов в радиусе рывка, сделано только {dashes_taken} рывков — добавить пре-позиционирование `facing` к врагу на 1 ход заранее!"
        )
    if trap_events.get("hatch", 0) + trap_events.get("ball", 0) >= 6:
        growth_points.append(
            f"[MED] Срабатывания ловушек ({dict(trap_events)}) — усилить приоритет кепки `cap` и буфер обхода вокруг известных траекторий шаров."
        )
    if p95_ms > 250.0:
        growth_points.append(f"[HIGH] Задержка расчёта p95={p95_ms:.1f}ms близка к 500ms бюджету — оптимизировать BFS/Beam.")
    if coins_held_peak >= 3:
        growth_points.append(
            f"[HIGH] Максимальный груз одной мыши составил {coins_held_peak} монет. Проверьте путь этого носителя до клетки эвакуации и место потери груза."
        )
    if not growth_points:
        growth_points.append("[OK] Критических потерь шагов не выявлено; фокус на масштабировании PPO Self-Play и оптимизации тайминга эвакуации.")

    report = {
        "ok": True,
        "round_name": round_name,
        "analyzed_at": datetime.datetime.now().isoformat(),
        "files": [f.name for f in log_paths],
        "turns_logged": n_turns,
        "turn_range": [min(turns), max(turns)] if turns else [0, 0],
        "explored_floor": len(cells),
        "explored_walls": len(walls),
        "bbox": bbox,
        "loot_seen": {
            "coins": len(coins),
            "cheese": len(cheese),
            "bags": len(bags),
            **{k: len(v) for k, v in equip_seen.items()},
        },
        "coins_held_peak": coins_held_peak,
        "equip_worn_peak": equip_worn_peak,
        "enemies_unique": len(enemies_seen),
        "dash_opportunities": dash_opportunities,
        "dashes_taken": dashes_taken,
        "step_efficiency_pct": round(step_eff, 1),
        "actions": dict(actions),
        "accepted_recalls": [accepted_recalls[t] for t in sorted(accepted_recalls)],
        "move_reasons": dict(move_reasons),
        "trap_events": dict(trap_events),
        "think_ms": {"p50": round(p50_ms, 2), "p95": round(p95_ms, 2), "max": round(max_ms, 2)},
        "http_codes": dict(move_http_codes),
        "growth_points": growth_points,
    }

    # Write markdown report to docs/
    md_path = DOCS_DIR / f"post_game_{round_name}.md"
    md_lines = [
        f"# Пост-игровой разбор раунда `{round_name}`",
        f"Дата анализа: `{report['analyzed_at']}` | Файлов логов: `{len(log_paths)}` | Ходов: `{n_turns}` (`{report['turn_range'][0]}..{report['turn_range'][1]}`)",
        "",
        "## Ключевые метрики",
        f"- **Эффективность шагов:** `{step_eff:.1f}%` (`{total_steps_done}/{total_steps_req}`)",
        f"- **Время расчёта (ms):** `p50={p50_ms:.2f}ms`, `p95={p95_ms:.2f}ms`, `max={max_ms:.2f}ms` | HTTP: `{dict(move_http_codes)}`",
        f"- **Открыто карты:** `{len(cells)}` пола, `{len(walls)}` стен | BBox: `X=[{bbox['x_min']}..{bbox['x_max']}], Y=[{bbox['y_min']}..{bbox['y_max']}]`",
        f"- **Лут увиденный:** `{report['loot_seen']}` | Пик монет в кармане: `{coins_held_peak}` | Пик шмота: `{equip_worn_peak}`",
        f"- **Боёвка:** уникальных врагов `{len(enemies_seen)}`, окон рывка `{dash_opportunities}`, выполнено рывков `{dashes_taken}`",
        f"- **Действия:** `{dict(actions)}`",
        f"- Сервер принял {len(accepted_recalls)} команд на отзыв отряда. В карманах в момент подачи было суммарно {sum(r['coins'] for r in accepted_recalls.values())} монет.",
        f"- **Причины исходов шагов:** `{dict(move_reasons)}`",
        f"- **События ловушек:** `{dict(trap_events)}`",
        "",
        "## Точки роста (Actionable Growth Points)",
    ]
    for gp in growth_points:
        md_lines.append(f"- {gp}")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Save JSON summary for vis/
    (STATE_DIR / "last_post_game.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rn = sys.argv[1] if len(sys.argv) > 1 else "dats-escape-test-1"
    rep = analyze_live_logs(rn)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
