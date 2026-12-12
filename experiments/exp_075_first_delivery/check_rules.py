"""Check the first-delivery gates through public observations and the ordinary act path."""
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

def mouse(i, pos, coins=2):
    return dict(id=str(i),position=list(pos),hp=100,speed=8,facing='left',pocket=dict(coins=coins,cheese=1),
                equipment=dict(cap=0,armor=0,boots=0,belt=0),dashCooldown=0,immunityTurns=0)

def obs(turn,mice):
    return dict(roundId='test', turnNo=turn,size=[823,823],mice=mice,cells=[[x,411] for x in range(609,630)])
def check(n, start, x=615, delivered=False):
    a=create_agent(*VARIANTS['patient_retry'])
    if delivered:
        o=obs(start-2,[mouse('cargo',(412,411))])
        o['evacuationCells']=[[411,411]]
        a.act(o)
        o=obs(start-1,[])
        o['moves']=[dict(mouseId='cargo',position=[411,411],alive=True,steps=1,action='move',completed=True)]
        a.act(o)
        assert a.mem.delivered_cargo
    mice=[mouse(i,(x+i,411)) for i in range(n)]
    for turn in range(start,start+57):
        cmd=a.act(obs(turn,mice))
        if cmd.get('recall'):return turn
    return None

if __name__=='__main__':
    assert check(2,100)==152
    assert check(2,548)==600
    assert check(2,549) is None
    assert check(3,100) is None
    assert check(2,100,x=500) is None
    assert check(2,100,delivered=True) is None
    a=create_agent(*VARIANTS['patient_retry'])
    mice=[mouse(i,(615+i,411)) for i in range(3)]
    for t in range(100,160):
        assert not a.act(obs(t,mice)).get('recall')
    for t in range(160,176):
        assert not a.act(obs(t,mice[:2])).get('recall')
    assert a.act(obs(176,mice[:2])).get('recall')
    # Both survivors still trail their prior best, but one is closing in again.
    for t in range(177,193):
        mice[0]['position']=[650,411]
        a.act(obs(t,mice[:2]))
    mice[0]['position']=[641,411]
    assert not a.act(obs(193,mice[:2])).get('recall')
    print('8/8: fresh wave, deadline on both sides, three survivors, near exit, cargo delivered, grace and recent progress.')
