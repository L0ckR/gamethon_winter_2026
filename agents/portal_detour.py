"""Estimate a teleport shortcut from the public, partially explored maze."""

import math

import numpy as np

from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_VOID, TELEPORT_RADIUS, mouse_speed
from sim.pathfinder import bfs_distance_field


def frontier_distances(grid, penalties, start, target, horizon=40):
    """Walking distance to a visible exit or a frontier advancing toward the goal."""
    x, y = start
    x0, y0 = max(0, x - horizon), max(0, y - horizon)
    box = grid[y0 : y + horizon + 1, x0 : x + horizon + 1]
    walk = ((box == CELL_FLOOR) | (box == CELL_EXIT)) & (
        penalties[y0 : y + horizon + 1, x0 : x + horizon + 1] < 35
    )
    fog = box == CELL_VOID
    frontier = np.zeros_like(walk)
    frontier[1:, :] |= fog[:-1, :]
    frontier[:-1, :] |= fog[1:, :]
    frontier[:, 1:] |= fog[:, :-1]
    frontier[:, :-1] |= fog[:, 1:]
    yy, xx = np.ogrid[y0 : y0 + box.shape[0], x0 : x0 + box.shape[1]]
    inward = (xx - target[0]) ** 2 + (yy - target[1]) ** 2 <= max(
        0, math.dist(start, target) - 4
    ) ** 2
    # At the edge of the search window a known corridor may continue inward.
    frontier[:, [0, -1]] = True
    frontier[[0, -1], :] = True
    sy, sx = np.where(walk & ((frontier & inward) | (box == CELL_EXIT)))
    if not len(sx):
        return None
    return bfs_distance_field(walk.astype(np.uint8), sx, sy), x0, y0


def portal_detour(agent, mouse, target, reserved, occupied, follower):
    start = tuple(mouse["position"])
    speed = mouse_speed(mouse)
    turn = agent.mem.turn_no
    nearby = [
        p
        for p, (kind, active) in agent.mem.traps.items()
        if kind == "teleport"
        and turn >= active
        and 0 < abs(p[0] - start[0]) + abs(p[1] - start[1]) <= 2 * speed
        and p not in reserved
        and p not in occupied
        and p not in agent._ball_danger
        and turn >= agent._portal_retry_after.get((mouse["id"], p), 0)
    ]
    if not nearby:
        return []
    field = frontier_distances(agent._world_grid, agent._world_pen, start, target)
    if field is None:
        return []
    distances, x0, y0 = field
    # An unreachable frontier can still be bypassed by landing on its other side.
    limit = 80
    walking = int(distances[start[1] - y0, start[0] - x0])
    if walking < 0 and agent.cfg.get("portal_requires_known_walk"):
        return []
    walking = limit if walking < 0 else min(limit, walking)
    if walking < 3 * speed:
        return []
    best_gain = speed
    chosen = []
    for p in nearby:
        path = agent._local_bfs_path(start, p, 2 * speed, avoid_teleports=True)
        if not path or any(q in agent.mem.traps for q in path[:-1]):
            continue
        if any(
            q in agent._ball_danger
            or q in agent.mem.temp_blocked
            or q in agent.mem.forbidden_cells
            or q in agent.mem.wall_cells
            or q in occupied
            for q in path
        ):
            continue
        if follower and any(q not in agent.mem.proven_safe for q in path[:-1]):
            continue
        steps = path[:speed]
        if steps[-1] in reserved or steps[-1] in occupied:
            continue
        total = mass = 0.0
        for dy in range(-TELEPORT_RADIUS, TELEPORT_RADIUS + 1):
            for dx in range(-TELEPORT_RADIUS, TELEPORT_RADIUS + 1):
                if dx * dx + dy * dy > TELEPORT_RADIUS**2:
                    continue
                x, y = q = p[0] + dx, p[1] + dy
                if (
                    not (0 <= x < agent._W and 0 <= y < agent._H)
                    or q == p
                    or q in occupied
                ):
                    continue
                terrain = agent._world_grid[y, x]
                if terrain == CELL_VOID:
                    # Unknown terrain supplies no evidence of a shortcut.
                    total += 0.5 * walking
                    mass += 0.5
                elif terrain == CELL_FLOOR:
                    remaining = (
                        int(distances[y - y0, x - x0])
                        if 0 <= y - y0 < distances.shape[0]
                        and 0 <= x - x0 < distances.shape[1]
                        else -1
                    )
                    cost = limit if remaining < 0 else min(limit, remaining)
                    if q in agent._ball_danger or q in agent.mem.traps:
                        cost = limit
                    total += cost
                    mass += 1
        if not mass:
            continue
        gain = walking - math.ceil(len(path) / speed) * speed - total / mass
        if gain > best_gain:
            best_gain, chosen = gain, steps
            estimate = {
                "turn": turn,
                "mouse_id": mouse["id"],
                "entrance": p,
                "approach": len(path),
                "walk_cost": walking,
                "expected_after": round(total / mass, 2),
                "gain": round(gain, 2),
            }
    if chosen:
        agent.portal_plans.append(estimate)
    if chosen and chosen[-1] in nearby:
        agent._portal_retry_after[mouse["id"], chosen[-1]] = turn + 12
    return chosen
