"""Contract checks for public arena geometry, evacuation visibility and early return cost."""
import random
from agents.memory import WorldMemory
from sim.maze_gen import random_maze_config
from experiments.exp_036_bc_synthetic.generate import make_engine
from experiments.exp_040_joint_cmpo.train import public
from ml.event_reward import EventReward, EventWeights
from sim.constants import CELL_EXIT

def verify():
    sizes = {2*random_maze_config(random.Random(s),"server_observed").radius+7 for s in range(20)}
    assert sizes=={823,911}
    eng = make_engine(42, ("hero",))
    eng.fov_range = 4
    eng._recompute_observations()
    obs = public(eng, "hero")
    assert obs["size"] == [eng.maze.width,eng.maze.height] and "evacuationCells" not in obs
    memory = WorldMemory()
    memory.update(obs)
    assert memory.center_est == tuple(i//2 for i in obs["size"]) and not memory.exit_cells
    x,y = eng.maze.exit_cells[0]
    m = eng.teams["hero"].mice[0]
    m.x,m.y,m.in_spawn = x,y,False
    eng._recompute_observations()
    obs = public(eng,"hero")
    expected = set(map(tuple,obs["cells"])) & eng._exit_set
    assert (x,y) in expected and set(map(tuple,obs["evacuationCells"]))==expected
    memory.update(obs)
    assert all(memory.get_cell(*p)==CELL_EXIT for p in expected)
    memory.update(dict(obs,turnNo=obs["turnNo"]+1,evacuationCells=[]))
    assert expected <= memory.exit_cells
    memory.update(dict(roundId="next",turnNo=0,size=[40,60],mice=[],cells=[]))
    assert memory.map_size==(40,60) and not memory.exit_cells
    eng.step({"hero":{"mice":[]}})
    assert eng.teams["hero"].step_evac_mice==1
    huge = WorldMemory()
    huge.update(dict(roundId="big",turnNo=0,size=[999999,600000],cells=[[2,2]],mice=[]))
    assert huge.center_est==(499999,300000) and huge.W*huge.H < 10000
    mask = huge.get_walkable_mask()
    assert not mask[2-huge.oy,-1-huge.ox] and mask[2-huge.oy,2-huge.ox]
    eng = make_engine(73,("hero",))
    tracker = EventReward(eng,"hero",EventWeights(first_return_cost=.5))
    for turn in range(2):
        tracker.before_step(eng,public(eng,"hero"))
        c={"mice":[]}
        eng.step({"hero":c})
        prev=dict(tracker.totals)
        tracker.after_step(eng,c)
        assert tracker.totals["first_returns"]-prev.get("first_returns",0)==(-.5 if turn==0 else 0)
        assert tracker.totals["repeats"]-prev.get("repeats",0)==(0 if turn==0 else -3)
    print("Arena geometry, FOV, reset, evacuation and first/third visit checks passed.")

if __name__=="__main__":
    verify()
