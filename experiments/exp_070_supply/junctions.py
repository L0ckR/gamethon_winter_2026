"""Count open exits on fully seen 4-cell maze junctions, excluding both ring corridors."""
from pathlib import Path
import json
import random
import numpy as np
from sim.constants import CELL_FLOOR,CELL_WALL
from sim.maze_gen import generate_maze,random_maze_config

OUT=Path(__file__).parent
def count(grid):
    cy,cx=np.array(grid.shape)//2
    yy,xx=np.mgrid[4:grid.shape[0]-4:4,4:grid.shape[1]-4:4]
    rr=np.hypot(xx-cx,yy-cy)/min(cx,cy)
    valid=(grid[yy,xx]==CELL_FLOOR)&(rr>.20)&(rr<.85)&(np.abs(rr-.5)>.08)
    edges=np.stack([grid[yy,xx-2],grid[yy,xx+2],grid[yy-2,xx],grid[yy+2,xx]])
    valid &= ((edges==CELL_FLOOR)|(edges==CELL_WALL)).all(axis=0)
    return np.bincount((edges[:,valid]==CELL_FLOOR).sum(axis=0),minlength=5).tolist()

def observed(n):
    grid=None
    for f in (OUT.parent/'live_logs').glob(f'dats-escape-test-{n}_*.jsonl'):
        for line in f.open():
            if not line.endswith('}\n'):continue
            o=json.loads(line).get('obs') or {}
            if not o.get('size'):continue
            if grid is None:grid=np.zeros(tuple(o['size'][::-1]),dtype='u1')
            for key,kind in [('walls',CELL_WALL),('cells',CELL_FLOOR)]:
                if o.get(key):
                    xy=np.asarray(o[key])
                    grid[xy[:,1],xy[:,0]]=kind
    return grid

if __name__=='__main__':
    out={}
    for n in (49,50,51):
        real=observed(n)
        cfg=random_maze_config(random.Random(n),'server_calibrated_full')
        cfg.radius=(len(real)-7)//2
        cfg.room_stride=4
        generated=generate_maze(cfg,n).grid
        out[n]={'live':count(real),'sim_on_same_visible_coordinates':count(np.where(real!=0,generated,0))}
    (OUT/'junctions.json').write_text(json.dumps(out,indent=2))
    print(out)
