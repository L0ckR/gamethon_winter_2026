"""Measure search width and CPU/CUDA parity on the same recorded public observations."""
from collections import Counter
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch

from agents import evac_scout
from agents.evac_scout import WaypointScoutAgent
from sim.cuda_routes import CudaRoutes, best_routes, cpu_distances, pack_graph, untested_cells
from sim.pathfinder import FreespaceAStarWorkspace

DIR = Path(__file__).parent
TURNS = (10, 125, 208, 345)

def observations():
    rows = {}
    for path in sorted((DIR.parent / "live_logs").glob("dats-escape-test-48_*.jsonl")):
        for line in path.open():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("_type") == "turn" and row["obs"]["roundId"] == "18557-a11840":
                rows[row["obs"]["turnNo"]] = row
    return rows

def run():
    assert torch.cuda.is_available()
    agent = WaypointScoutAgent({})
    calls = Counter()
    timings, results, graphs = [], [], {}
    corridor, astar = evac_scout.corridor_route, FreespaceAStarWorkspace.plan
    def counted_corridor(*args, **kwargs):
        calls["corridor"] += 1
        return corridor(*args, **kwargs)
    def counted_astar(*args, **kwargs):
        calls["astar"] += 1
        return astar(*args, **kwargs)
    previous = None
    with patch.object(evac_scout, "corridor_route", counted_corridor), patch.object(FreespaceAStarWorkspace, "plan", counted_astar):
        for turn, row in sorted(observations().items()):
            if turn > max(TURNS):
                break
            obs = row["obs"]
            if previous:
                valid = previous["obs"]["turnNo"] == turn-1 and previous.get("move_http") == 200
                agent.mem.last_cmd_paths = {m["id"]: m["path"] for m in previous["cmd"].get("mice", []) if m.get("path")} if valid else {}
            tick = time.perf_counter()
            agent.act(obs)
            timings.append((time.perf_counter()-tick)*1000)
            previous = row
            if turn not in TURNS:
                continue
            mice = obs.get("mice", [])
            positions = np.asarray([m["position"] for m in mice])
            spawn = [agent._is_in_own_spawn(*m["position"],turn) for m in mice]
            hurt = [m["hp"] <= 50 and not m["equipment"]["cap"] for m in mice]
            cx,cy,radius = agent._get_center_radius()
            for h in (42, 84, 823):
                tick = time.perf_counter()
                bounds = (agent.mem.ox, agent.mem.oy, agent.mem.ox+agent.mem.W, agent.mem.oy+agent.mem.H)
                graph = pack_graph(agent._world_grid, agent._world_pen, positions, (cx,cy), radius,
                                   h, spawn, hurt, bounds)
                packing = (time.perf_counter()-tick)*1000
                coords, neighbors, incoming, fog, _, roots, costs, _, _ = graph
                batches = [1] if turn != 208 else [1, 16]
                for repeat in batches:
                    def repeat_rows(x): return np.tile(x,(repeat,1)) if x.ndim==2 else np.tile(x,repeat)
                    tick = time.perf_counter()
                    rs, cs = repeat_rows(roots), repeat_rows(costs)
                    leaves = repeat_rows(graph[7])
                    exact = graph[4] | (graph[8] == 0)
                    if repeat > 1:
                        # One possible hidden map per squad, shared by its mice. Scenario zero is observed terrain.
                        rng = np.random.default_rng(20261212 + turn)
                        untested = untested_cells(coords, agent._untested_pen, fog, agent.mem.traps)
                        untested[roots] = False
                        for j in range(1, repeat):
                            hidden = (rng.random(len(coords)) < 0.0145) & untested & ~fog
                            for mouse_index, is_wounded in enumerate(hurt):
                                row_index = j * len(roots) + mouse_index
                                cs[row_index, hidden] += 1e12 if is_wounded else 180
                    prep_ms = (time.perf_counter()-tick)*1000
                    cpu_distances(neighbors, fog, rs, cs)
                    times = []
                    for _ in range(3):
                        tick=time.perf_counter();cpu,expanded=cpu_distances(neighbors, fog, rs, cs)
                        times.append((time.perf_counter()-tick)*1000)
                    cpu_ms=statistics.median(times)
                    shape=(int(np.ceil(len(coords)/512))*512,len(rs))
                    cold = None
                    if shape not in graphs:
                        tick=time.perf_counter(); graphs[shape]=CudaRoutes(*shape); torch.cuda.synchronize()
                        cold=(time.perf_counter()-tick)*1000
                    solver=graphs[shape]
                    times=[]
                    for _ in range(3):
                        tick=time.perf_counter();gpu,sweeps=solver.solve(incoming,rs,cs)
                        times.append((time.perf_counter()-tick)*1000)
                    gpu_ms=statistics.median(times)
                    np.testing.assert_allclose(gpu,cpu,rtol=0.00001,atol=.01)
                    args = (neighbors, fog, exact, rs, cs, leaves, graph[8])
                    picked_cpu, objective_cpu = best_routes(*args, cpu)
                    tick = time.perf_counter()
                    picked_gpu, objective_gpu = best_routes(*args, gpu)
                    rank_ms = (time.perf_counter() - tick)*1000
                    np.testing.assert_array_equal(picked_cpu, picked_gpu)
                    np.testing.assert_allclose(objective_cpu, objective_gpu, atol=.01)
                    endpoints = [dict(end=coords[end].tolist(), first=coords[first].tolist(), steps=int(length))
                                 if end >= 0 else None for end, first, length in picked_cpu[:len(roots)]]
                    different = sum(int(not np.array_equal(picked_cpu[j, 0:2], picked_cpu[j%len(roots), 0:2]))
                                    for j in range(len(roots),len(rs)))
                    results.append(dict(turn=turn,horizon=h,queries=len(rs),scenario_maps=repeat,
                                        graph_nodes=len(coords),mean_reachable=round(float(expanded.mean()),1),
                                        pack_ms=round(packing,3),scenario_prep_ms=round(prep_ms,3),
                                        route_selection_ms=round(rank_ms,3),cpu_ms=round(cpu_ms,3),
                                        gpu_ms=round(gpu_ms,3),gpu_graph_init_ms=cold,
                                        cuda_relaxations=sweeps,verified_endpoints=endpoints,
                                        changed_endpoint_or_first_step=different,
                                        cpu_total_ms=round(packing+prep_ms+cpu_ms+rank_ms,3),
                                        cuda_total_ms=round(packing+prep_ms+gpu_ms+rank_ms,3)))
                    print(turn,h,len(rs),round(cpu_ms,2),round(gpu_ms,2),flush=True)
    data=dict(device=torch.cuda.get_device_name(),round_id="18557-a11840",replayed_frames=len(timings),
              policy="exp_060 replay on recorded test-48 positions",calls=dict(calls),
              policy_median_ms=round(statistics.median(timings[1:]),3),
              policy_p95_ms=round(float(np.percentile(timings[1:],95)),3),benchmarks=results)
    (DIR/'cuda_benchmark.json').write_text(json.dumps(data,indent=2))

if __name__ == "__main__":
    run()
