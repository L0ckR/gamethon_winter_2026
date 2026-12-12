"""Navigation-only regression on connected portions of observed server floor."""
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS
from sim.constants import CELL_FLOOR, CELL_WALL, DIR_NAMES, DIR_VEC
from sim.fov import compute_mouse_fov
from sim.pathfinder import bfs_distance_field

OUT = Path(__file__).parent

def arena(n):
    rows = {}
    for p in sorted((OUT.parent/"live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),key=lambda p:p.name[-21:]):
        with p.open() as stream:
            for line in stream:
                if line.endswith("}\n"):
                    r=json.loads(line)
                    if r.get("_type")=="turn":rows[r["obs"]["turnNo"]]=r["obs"]
    w,h=next(iter(rows.values()))["size"]
    grid = np.full((h,w),CELL_WALL,dtype=np.uint8)
    for o in rows.values():
        for x,y in o.get("cells") or []:grid[y,x]=CELL_FLOOR
    for o in rows.values():
        for x,y in o.get("walls") or []:grid[y,x]=CELL_WALL
    center=(w//2,h//2)
    selected=[]
    for t,o in sorted(rows.items()):
        for m in o.get("mice") or []:
            pos=tuple(m["position"])
            if not m["pocket"]["coins"] or grid[pos[1],pos[0]] != CELL_FLOOR:continue
            if any(math.dist(pos,p[1])<70 for p in selected):continue
            ds=bfs_distance_field((grid==CELL_FLOOR).astype(np.uint8),np.array([pos[0]]),np.array([pos[1]]))
            ys,xs=np.where(ds>=0)
            threshold=math.dist(pos,center)-55
            eligible=np.hypot(xs-center[0],ys-center[1])<=threshold
            if not eligible.any():continue
            selected.append((t,pos,DIR_NAMES.index(m["facing"]),threshold,int(ds[ys[eligible],xs[eligible]].min())))
            if len(selected)==3:return grid,center,selected
    return grid,center,selected

def run(grid,center,case,variant):
    t,start,facing,threshold,oracle=case
    a=create_agent(*VARIANTS[variant]);w=h=grid.shape[0]
    a._world_grid=np.zeros_like(grid)
    a._world_pen=np.zeros(grid.shape,np.float32)
    a._W,a._H=w,h
    occ=np.zeros_like(grid)
    pos=start;best=math.dist(pos,center);visits=Counter()
    for tick in range(150):
        a.mem.turn_no=tick
        x,y=pos
        x0,y0=max(0,x-41),max(0,y-41);box=np.s_[y0:y+42,x0:x+42]
        visible=compute_mouse_fov(x-x0,y-y0,facing,grid[box],occ[box],40)!=0
        a._world_grid[box][visible]=grid[box][visible]
        a._world_pen[box][visible & (grid[box]==CELL_FLOOR)]=0.35
        recent=a._recent_pos.setdefault("mouse",[])
        recent.append(pos)
        a.mem.mouse_stuck_turns["mouse"]=(a.mem.mouse_stuck_turns.get("mouse",0)+1 if len(recent)>=2 and recent[-2]==pos else 0)
        visits[pos]+=1
        path=a._plan_freespace("mouse",pos,center,False,center,w/2,False)
        for nx,ny in path[:8]:
            if grid[ny,nx]==CELL_WALL:
                a._world_grid[ny,nx]=CELL_WALL
                break
            assert abs(nx-pos[0])+abs(ny-pos[1])==1
            facing=DIR_VEC.index((nx-pos[0],ny-pos[1]))
            pos=(nx,ny);a._world_pen[ny,nx]=0
        best=min(best,math.dist(pos,center))
        if best<=threshold:break
    return {"start_turn":t,"position":start,"variant":variant,"shortest_possible_steps":oracle,
            "turns":tick+1,"reached":best<=threshold,"best_inward":round(math.dist(start,center)-best,1),
            "most_repeated_position":visits.most_common(1)[0]}

if __name__=="__main__":
    results=[]
    for n in (48,49,50,51,52):
        grid,center,selected=arena(n)
        for case in selected:
            for variant in ("portal_only","maze_distance"):
                row=run(grid,center,case,variant)
                results.append({"round":n,**row})
                print(n,case[0],variant,row["turns"],row["best_inward"],flush=True)
    (OUT/"navigation.json").write_text(json.dumps(results,indent=2))
