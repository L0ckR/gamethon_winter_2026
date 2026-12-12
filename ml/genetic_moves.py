"""Evolve alternative single-mouse paths only when the policy repeatedly stalls."""
import random
import zlib

from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, mouse_speed


def choose_path(mem, mouse, history):
    mid = mouse["id"]
    start = tuple(mouse["position"])
    speed = mouse_speed(mouse)
    rng = random.Random(zlib.crc32(str(mid).encode()) ^ mem.turn_no)
    horizon = 2*speed
    dirs = [(1,0),(0,1),(-1,0),(0,-1)]
    danger = mem.ball_danger_cells | mem.forbidden_cells | set(mem.temp_blocked)
    cache = {}
    def evaluate(genes):
        if genes in cache:
            return cache[genes]
        pos = start
        path = []
        seen = {start}
        reward = 0.
        for i,g in enumerate(genes):
            dx,dy = dirs[g]
            p = pos[0]+dx,pos[1]+dy
            cell = mem.get_cell(*p)
            if cell not in (CELL_FLOOR,CELL_EXIT,CELL_SPAWN) or p in danger or p in mem.traps:
                break
            if cell == CELL_SPAWN and mem.get_cell(*pos) != CELL_SPAWN:
                break
            reward += .2 - 1.5*(p in seen) - .8*history.get(p,0)
            if p not in seen:
                reward += 3*(p in mem.coins) + 4*(p in mem.bags) + 8*(cell==CELL_EXIT)
            seen.add(p)
            path.append(p)
            pos=p
        if path:
            reward += .35 * (abs(pos[0]-start[0])+abs(pos[1]-start[1]))
            if mouse.get("pocket",{}).get("coins"):
                reward += mem.exit_distance(*start)-mem.exit_distance(*pos)
        else:
            reward -= 10
        cache[genes] = (reward,path)
        return cache[genes]
    population = [tuple([g]*horizon) for g in range(4)]
    population.extend(tuple(rng.randrange(4) for _ in range(horizon)) for _ in range(12))
    for _ in range(4):
        elite = sorted(population,key=lambda g:evaluate(g)[0],reverse=True)[:4]
        population = elite.copy()
        for _ in range(12):
            cut=rng.randrange(1,horizon)
            child=list(rng.choice(elite)[:cut]+rng.choice(elite)[cut:])
            child[rng.randrange(horizon)]=rng.randrange(4)
            population.append(tuple(child))
    best = max(population,key=lambda g:evaluate(g)[0])
    return evaluate(best)[1][:speed]
