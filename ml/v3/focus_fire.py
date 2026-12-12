"""Resolve a policy-selected fight into a joint finishing attack."""
from itertools import combinations

from sim.constants import mouse_dash_range


def boost_worth_it(mouse: dict, enemy: dict, is_kill: bool) -> bool:
    """Return True if spending 1 cheese for +3 dash range is economically justified."""
    if not is_kill:
        return False
    pocket = mouse.get("pocket") or {}
    cheese = int(pocket.get("cheese", 0))
    hp = int(mouse.get("hp", 100))
    my_coins = int(pocket.get("coins", 0))
    enemy_coins = int((enemy.get("pocket") or {}).get("coins", 0))
    if cheese >= 2 and hp >= 75:
        return True
    if cheese >= 1 and hp >= 80 and my_coins <= 2 and enemy_coins >= 2:
        return True
    return False


def coordinate_finish(ctx, macros, visible, unsafe, dash0, flank0, heal, allow_duel=False):
    from collections import Counter
    votes = Counter()
    for action in macros:
        if dash0 <= action < heal:
            votes[(action - dash0) if action < flank0 else (action - flank0)] += 1
    voted_slots = [s for s, _ in votes.most_common()]
    voted_slots.sort(
        key=lambda s: (
            -votes[s],
            -(int(ctx.enemies[s].get("pocket", {}).get("coins", 0)) if s < len(ctx.enemies) else 0),
            int(ctx.enemies[s].get("hp", 100)) if s < len(ctx.enemies) else 100,
        )
    )
    voted_set = set(voted_slots)
    unvoted_slots = [s for s in range(len(ctx.enemies)) if s not in voted_set]
    unvoted_slots.sort(
        key=lambda s: (
            -int(ctx.enemies[s].get("pocket", {}).get("coins", 0)),
            int(ctx.enemies[s].get("hp", 100)),
        )
    )
    ordered_targets = [(s, True) for s in voted_slots] + [(s, False) for s in unvoted_slots]

    starts = {tuple(m["position"]) for m in ctx.mice}
    for slot, is_voted in ordered_targets:
        if slot >= len(ctx.enemies):
            continue
        enemy = ctx.enemies[slot]
        if enemy["id"] not in visible or enemy.get("immunityTurns", 0):
            continue
        options = []
        for i, mouse in enumerate(ctx.mice):
            route = ctx.dash_opts[i].get(slot)
            if not route or macros[i] == heal or mouse["id"] not in (enemy.get("seenBy") or []):
                continue
            path, boost, damage = route
            start = tuple(mouse["position"])
            stop = path[-2] if len(path) > 1 else start
            if ((stop in starts and stop != start) or any(unsafe(c) for c in path)
                    or mouse.get("hp", 100) <= 50 or mouse.get("pocket", {}).get("coins", 0) >= 4):
                continue
            # Ignore the target's own threat when it is on cooldown; avoid other ready enemies.
            if any(e["id"] != enemy["id"] and e.get("dashCooldown", 0) == 0
                   and abs(e["position"][0]-stop[0])+abs(e["position"][1]-stop[1]) <= mouse_dash_range(e) + 1
                   for e in visible.values()):
                continue
            options.append((i, stop, damage, boost))
        for n in range(1, len(options) + 1):
            best = None
            for group in combinations(options, n):
                if len({stop for _, stop, _, _ in group}) < n:
                    continue
                if any(x[3] and not boost_worth_it(ctx.mice[x[0]], enemy, is_kill=True) for x in group):
                    continue
                if not is_voted:
                    if any(ctx.mice[x[0]].get("hp", 100) < 75 for x in group):
                        continue
                    if any(x[3] for x in group):
                        if int((enemy.get("pocket") or {}).get("coins", 0)) < 2:
                            continue
                        if any(
                            x[3] and (
                                int((ctx.mice[x[0]].get("pocket") or {}).get("cheese", 0)) < 2
                                or int(ctx.mice[x[0]].get("hp", 100)) < 80
                            )
                            for x in group
                        ):
                            continue
                damages = [item[2] for item in group]
                # Conservative bound independent of engine hit order.
                damage = sum(damages) - (max(damages) if enemy.get("equipment", {}).get("armor") else 0)
                if damage < enemy.get("hp", 100):
                    continue
                cost = (sum(x[3] for x in group), -damage)
                if best is None or cost < best[0]:
                    best = cost, group
            if best:
                result = list(macros)
                for i, _, _, _ in best[1]:
                    result[i] = dash0 + slot
                return result
        # A healthy mouse may take a free favorable hit (or 2-on-1 armor strip) on a voted target.
        if is_voted and allow_duel:
            has_armor = bool(enemy.get("equipment", {}).get("armor"))
            if has_armor and enemy.get("dashCooldown", 0) > 0:
                safe_opts = [
                    (i, stop, damage) for i, stop, damage, boost in options
                    if not boost and ctx.mice[i].get("hp", 100) >= 80 and ctx.mice[i].get("pocket", {}).get("coins", 0) < 3
                ]
                best_strip = None
                for a, b in combinations(safe_opts, 2):
                    if a[1] != b[1] and max(a[2], b[2]) >= 50:
                        score = (-(a[2] + b[2]), -(ctx.mice[a[0]].get("hp", 100) + ctx.mice[b[0]].get("hp", 100)))
                        if best_strip is None or score < best_strip[0]:
                            best_strip = (score, a[0], b[0])
                if best_strip:
                    result = list(macros)
                    result[best_strip[1]] = dash0 + slot
                    result[best_strip[2]] = dash0 + slot
                    return result
            elif not has_armor:
                favorable = []
                for i, stop, damage, boost in options:
                    mouse = ctx.mice[i]
                    if (boost or mouse.get("hp", 100) < 80 or mouse.get("pocket", {}).get("coins", 0) >= 3
                            or damage < 30 or (enemy.get("dashCooldown", 0) <= 0 and damage < 50)):
                        continue
                    favorable.append((-damage, -mouse.get("hp", 100), i))
                if favorable:
                    result = list(macros)
                    result[min(favorable)[2]] = dash0 + slot
                    return result
    return macros
