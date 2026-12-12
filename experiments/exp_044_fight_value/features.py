"""Public pre-action features; each row describes one candidate squad plan."""

from sim.constants import DIR_NAMES


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def focus_enemy(obs, plan):
    enemies = obs.get("enemy", [])
    targets = {m.get("target") for m in plan["mice"]}
    if not enemies or not obs["mice"]:
        return None
    return min(
        enemies,
        key=lambda e: (
            e["id"] not in targets,
            min(distance(e["position"], m["position"]) for m in obs["mice"]),
            e["id"],
        ),
    )


def context(obs, plan, enemy):
    near = min(distance(m["position"], enemy["position"]) for m in obs["mice"])
    ready = enemy.get("dashCooldown", 0) == 0
    targeted = any(m.get("target") == enemy["id"] for m in plan["mice"])
    return f"{int(near <= 3)}:{int(ready)}:{int(targeted)}"


def vector(obs, mem, plan):
    mice = obs["mice"]
    enemies = obs.get("enemy", [])
    foes = {e["id"]: e for e in enemies}
    commands = {m["id"]: m for m in plan["mice"]}
    cargo = sum((m.get("pocket") or {}).get("coins", 0) for m in mice)
    strikes = {}
    attack = 0
    threatened = 0
    advance = 0
    exit_progress = 0
    closest_exit = 24
    for m in mice:
        cmd = commands.get(m["id"], {})
        path = cmd.get("path", [])
        target = foes.get(cmd.get("target"))
        end = (
            path[-2]
            if target and len(path) > 1
            else m["position"]
            if target or not path
            else path[-1]
        )
        if target:
            attack += 1
            rel = (DIR_NAMES.index(m["facing"]) - DIR_NAMES.index(target["facing"])) % 4
            strikes.setdefault(target["id"], []).append((50, 30, 20, 30)[rel])
        nearby = lambda p: min(
            (distance(p, e["position"]) for e in enemies), default=32
        )
        advance += nearby(m["position"]) - nearby(end)
        threatened += sum(
            e.get("dashCooldown", 0) == 0 and distance(e["position"], end) <= 4
            for e in enemies
        )
        if (m.get("pocket") or {}).get("coins", 0):
            before = min(
                (distance(m["position"], p) for p in mem.exit_cells), default=24
            )
            after = min((distance(end, p) for p in mem.exit_cells), default=24)
            closest_exit = min(closest_exit, before)
            exit_progress += max(-8, min(8, before - after)) * (
                m.get("pocket") or {}
            ).get("coins", 0)
    lethal = damage = 0
    for mid, values in strikes.items():
        e = foes[mid]
        dmg = (
            0
            if e.get("immunityTurns")
            else sum(values[int(bool((e.get("equipment") or {}).get("armor"))) :])
        )
        damage += min(dmg, e["hp"]) / 100
        lethal += dmg >= e["hp"]
    return [
        len(mice),
        len(enemies),
        sum(m["hp"] for m in mice) / 100,
        min(m["hp"] for m in mice) / 100,
        sum(e["hp"] for e in enemies) / 100,
        cargo,
        int(bool(cargo)),
        closest_exit / 24,
        attack,
        damage,
        lethal,
        threatened,
        advance / 5,
        exit_progress / 8,
        sum(bool(m.get("heal")) for m in plan["mice"]),
        sum((m.get("pocket") or {}).get("cheese", 0) for m in mice),
    ]
