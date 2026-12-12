"""Check the envelope against exact six-step reflections for every compatible hidden wall."""
import json
import numpy as np
from agents.archetypes import create_agent
from sim.constants import BALL_SPEED, CELL_FLOOR, CELL_VOID, CELL_WALL


def check():
    count = 0
    for horizontal in (True, False):
        for direction in (-1, 1):
            facing = ("left" if direction < 0 else "right") if horizontal else ("up" if direction < 0 else "down")
            point = (lambda i: (i,3)) if horizontal else (lambda i: (3,i))
            for end in range(13,20):
                agent = create_agent("waypoint_scout", {})
                grid = np.full((24,24), CELL_WALL, dtype=np.uint8)
                for i in range(4,20):
                    x,y=point(i)
                    grid[y,x] = CELL_FLOOR if i < 13 else CELL_VOID
                agent._world_grid=grid
                obs={'traps':[{'type':'ball','position':point(11),'facing':facing}]}
                p,d=11,direction
                for age in range(6):
                    danger=agent._fog_ball_sweep(obs if age==0 else {},100+age,5)
                    traversed={point(p)}
                    for _ in range(BALL_SPEED):
                        if not 4 <= p+d < end: d=-d
                        p+=d
                        traversed.add(point(p))
                    assert traversed <= danger, (horizontal,end,age,traversed-danger)
                    count+=1
                assert not agent._fog_ball_sweep({},109,5)
    return dict(compatible_sweeps=count,ball_speed=BALL_SPEED,unseen_turns=5)

if __name__=='__main__':
    print(json.dumps(check(),indent=2))
