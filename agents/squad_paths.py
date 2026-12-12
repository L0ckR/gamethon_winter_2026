"""Resolve friendly conflicts before submitting a team command."""
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, DIR_VEC
from sim.engine import _resolve_collisions


def coordinate_paths(obs, commands, mem, visits_by_mouse=None):
    mice = {m["id"]: m for m in obs.get("mice", [])}
    starts = {mid: tuple(m["position"]) for mid, m in mice.items()}
    occupied = set(starts.values())
    enemy_cells = {tuple(e["position"]) for e in obs.get("enemy", [])}
    reserved = set()
    commands = {c["id"]: dict(c) for c in commands if c["id"] in mice}
    result = {}

    # Dashes precede walks. A shared target is fine when approach cells are distinct.
    for mid, command in tuple(commands.items()):
        if not command.get("target"):
            continue
        approach = {tuple(p) for p in command.get("path", [])[:-1]}
        if approach & ((occupied - {starts[mid]}) | reserved | enemy_cells):
            commands[mid] = {"id": mid, "path": []}
            continue
        reserved.update(approach)
        result[mid] = command

    walking = {mid for mid, c in commands.items() if not c.get("target") and "path" in c}
    paths = {mid: [tuple(p) for p in commands[mid]["path"]] for mid in walking if commands[mid]["path"]}
    standing = {pos for mid, pos in starts.items() if mid not in paths} | reserved | enemy_cells
    _, colliding = _resolve_collisions(paths, starts, standing)
    if not colliding and walking == paths.keys():
        return list(commands.values())

    while walking:
        blocked = occupied | reserved | enemy_cells
        mid = min(walking, key=lambda x: (
            sum(tuple(p) in blocked - {starts[x]} for p in commands[x]["path"]),
            -int(mice[x].get("pocket", {}).get("coins", 0)), x,
        ))
        walking.remove(mid)
        start = starts[mid]
        path = []
        for point in commands[mid]["path"]:
            if tuple(point) in blocked - {start}:
                break
            path.append(tuple(point))
        if not path or path[-1] == start:
            x, y = start
            visits = (visits_by_mouse or {}).get(mid, {})
            available = []
            for dx, dy in DIR_VEC:
                pos = x + dx, y + dy
                cell = mem.get_cell(*pos)
                if (pos not in blocked and pos not in mem.forbidden_cells
                        and pos not in mem.traps and pos not in mem.ball_danger_cells
                        and (cell in (CELL_FLOOR, CELL_EXIT)
                             or cell == CELL_SPAWN and mem.get_cell(x, y) == CELL_SPAWN)):
                    available.append(pos)
            path = [min(available, key=lambda p: visits.get(p, 0))] if available else []
        if path:
            occupied.remove(start)
            reserved.update(path)
            if commands[mid].get("path") != [list(p) for p in path]:
                result[mid] = {"id": mid, "path": [list(p) for p in path]}
            else:
                result[mid] = commands[mid]

    result.update((mid, cmd) for mid, cmd in commands.items() if not cmd.get("target") and "path" not in cmd)
    return list(result.values())
