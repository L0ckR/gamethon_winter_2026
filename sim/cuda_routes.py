"""Exact batched shortest-path costs on the observed corridor graph."""
import heapq
import math

import numpy as np
from numba import njit
import torch
import triton
import triton.language as tl

from sim.constants import CELL_EXIT, CELL_SPAWN, CELL_VOID, CELL_WALL

INF = 1.0e12


def pack_graph(grid, penalty, mice, center, radius, horizon, allow_spawn, wounded, bounds=None):
    """Compact explored terrain and the one-cell frontier; keep per-mouse movement masks."""
    h, w = grid.shape
    bx, by, ex, ey = bounds or (0, 0, w, h)
    x0 = max(0, bx, int(mice[:, 0].min()) - horizon - 1)
    y0 = max(0, by, int(mice[:, 1].min()) - horizon - 1)
    x1 = min(w, ex, int(mice[:, 0].max()) + horizon + 2)
    y1 = min(h, ey, int(mice[:, 1].max()) + horizon + 2)
    crop = grid[y0:y1, x0:x1]
    known = crop != CELL_VOID
    adjacent = known.copy()
    adjacent[1:] |= known[:-1]
    adjacent[:-1] |= known[1:]
    adjacent[:, 1:] |= known[:, :-1]
    adjacent[:, :-1] |= known[:, 1:]
    mask = adjacent & (crop != CELL_WALL)
    ly, lx = np.nonzero(mask)
    xx, yy = lx + x0, ly + y0
    coords = np.column_stack((xx, yy))
    lookup = np.full((crop.shape[0] + 2, crop.shape[1] + 2), -1, np.int32)
    lookup[ly+1, lx+1] = np.arange(len(yy), dtype=np.int32)
    neighbors = np.stack((lookup[ly+1, lx+2], lookup[ly+1, lx],
                          lookup[ly+2, lx+1], lookup[ly, lx+1]), axis=1)
    terrain = grid[yy, xx]
    fog = terrain == CELL_VOID
    dist = np.hypot(xx-center[0], yy-center[1])
    roots = lookup[mice[:, 1]-y0+1, mice[:, 0]-x0+1]
    if np.any(roots < 0):
        raise ValueError("An observed mouse is outside the traversable corridor graph")
    base = penalty[yy, xx]
    costs, leaves = [], []
    for (x, y), spawn, hurt in zip(mice, allow_spawn, wounded):
        cheb = np.maximum(np.abs(xx-x), np.abs(yy-y))
        blocked = ((cheb > horizon) | (fog & (dist > radius)) |
                   ((terrain == CELL_SPAWN) & ((not spawn) | (np.abs(xx-x)+np.abs(yy-y)>8))) |
                   (base >= (180 if hurt else 99999)))
        costs.append(np.where(blocked, INF, 1 + base))
        leaves.append((fog | (cheb == horizon)) & ~blocked)
    # From a fog vertex there are no outgoing edges until the next observation.
    incoming = neighbors.copy()
    incoming[fog[np.maximum(neighbors, 0)]] = -1
    return (coords, neighbors, incoming, fog, terrain == CELL_EXIT, roots,
            np.asarray(costs, np.float32), np.asarray(leaves), dist)


def untested_cells(coords, floor_penalties, fog, known_traps):
    uncertain = (floor_penalties[coords[:, 1], coords[:, 0]] > 0) & ~fog
    if known_traps:
        width = floor_penalties.shape[1]
        trap_indices = np.fromiter((y * width + x for x, y in known_traps), np.int64)
        uncertain &= ~np.isin(coords[:, 1]*width + coords[:, 0], trap_indices)
    return uncertain


@njit(cache=True)
def cpu_distances(neighbors, fog, roots, costs):
    result = np.full(costs.shape, np.float32(INF))
    expanded = np.zeros(len(roots), np.int32)
    for i, root in enumerate(roots):
        result[i, root] = 0
        queue = [(np.float64(0.0), np.int64(root))]
        while queue:
            old, u = heapq.heappop(queue)
            if old != result[i, u]:
                continue
            expanded[i] += 1
            if fog[u] and u != root:
                continue
            for v in neighbors[u]:
                if v == -1:
                    continue
                new = np.float32(old + costs[i, v])
                if new < result[i, v]:
                    result[i, v] = new
                    heapq.heappush(queue, (np.float64(new), np.int64(v)))
    return result, expanded


@njit(cache=True)
def best_routes(neighbors, fog, exact, roots, costs, leaves, radial, distances):
    """Return endpoint, first step, step count and objective for each query."""
    picked = np.full((len(roots), 3), -1, np.int32)
    objectives = np.full(len(roots), np.inf)
    for i, root in enumerate(roots):
        reachable = distances[i] < 1e9
        use_exit = np.any(reachable & exact)
        end = -1
        for u in range(len(fog)):
            if u == root or not reachable[u]:
                continue
            if use_exit:
                if not exact[u]:
                    continue
                score = distances[i, u]
            else:
                if not leaves[i, u]:
                    continue
                score = distances[i, u] + 2.4 * radial[u]
            if score < objectives[i]:
                end, objectives[i] = u, score
        if end < 0:
            continue
        u, length, first = end, 0, end
        while u != root:
            previous = -1
            for v in neighbors[u]:
                if v >= 0 and (not fog[v] or v == root):
                    if previous < 0 or distances[i, v] < distances[i, previous]:
                        previous = v
            assert previous >= 0 and distances[i, previous] < distances[i, u]
            assert abs(distances[i, previous] + costs[i, u] - distances[i, u]) < .02
            first, u, length = u, previous, length + 1
        picked[i] = np.array((end, first, length), dtype=np.int32)
    return picked, objectives


@triton.jit
def relax(D, NEXT, EDGES, COST, N: tl.constexpr, BLOCK: tl.constexpr):
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1) * N
    valid = u < N
    best = tl.full((BLOCK,), 1.0e12, tl.float32)
    for k in tl.static_range(4):
        v = tl.load(EDGES + 4*u + k, mask=valid, other=-1)
        prev = tl.load(D + row + v, mask=valid & (v >= 0), other=1.0e12)
        best = tl.minimum(best, prev)
    weight = tl.load(COST + row + u, mask=valid, other=1.0e12)
    old = tl.load(D + row + u, mask=valid, other=1.0e12)
    tl.store(NEXT + row + u, tl.minimum(old, best + weight), mask=valid)


class CudaRoutes:
    """A captured block of relaxations; replay until a complete sweep is unchanged."""

    def __init__(self, nodes, batch):
        self.nodes = nodes
        self.batch = batch
        self.edges = torch.empty((nodes, 4), dtype=torch.int32, device="cuda")
        self.costs = torch.empty((batch, nodes), dtype=torch.float32, device="cuda")
        self.a = torch.full_like(self.costs, INF)
        self.b = torch.full_like(self.costs, INF)
        self.graph = torch.cuda.CUDAGraph()
        self.blocks = (triton.cdiv(nodes, 128), batch)
        self.edges.fill_(-1)
        self.costs.fill_(1)
        self._step(self.a, self.b)
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            for _ in range(16):
                self._step(self.a, self.b)
                self._step(self.b, self.a)

    def _step(self, a, b):
        relax[self.blocks](a, b, self.edges, self.costs, self.nodes, 128)

    def solve(self, incoming, roots, costs):
        used = incoming.shape[0]
        self.edges.fill_(-1)
        self.edges[:used].copy_(torch.from_numpy(incoming))
        self.costs[:, :used].copy_(torch.from_numpy(costs))
        self.a.fill_(INF)
        gpu_roots = torch.as_tensor(roots, device="cuda", dtype=torch.long)
        self.a.scatter_(1, gpu_roots[:, None], 0.0)
        # With positive edge weights every cheapest simple path has at most N-1 edges.
        for sweeps in range(1, math.ceil(self.nodes / 32) + 2):
            self.graph.replay()
            if torch.equal(self.a, self.b):
                return self.a[:, :used].cpu().numpy(), sweeps * 32
        raise RuntimeError("CUDA relaxation failed to converge")
