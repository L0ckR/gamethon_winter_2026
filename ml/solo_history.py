"""Append current map-relative position and four past decisions to solo entity input."""
from collections import deque


class SoloHistory:
    def __init__(self):
        self.entries = {}

    def encode(self, feats, mem, mouse):
        x,y = mouse["position"]
        cx,cy = mem.center_est or (x,y)
        radius = max(1,mem.radius_est)
        token = feats["allies"][1]
        token[:3] = ((x-cx)/radius,(y-cy)/radius,-1)
        feats["ally_mask"][1] = True
        for slot,(turn,pos,kind,heading) in enumerate(reversed(self.entries.get(mouse["id"],())),2):
            token = feats["allies"][slot]
            token[:3] = ((pos[0]-x)/16,(pos[1]-y)/16,-2)
            token[3+heading] = 1
            token[7+kind] = 1
            token[16] = min(1,(mem.turn_no-turn)/8)
            feats["ally_mask"][slot] = True

    def advance(self, obs, cmd):
        from sim.constants import NAME_TO_DIR
        by_id = {c["id"]:c for c in cmd.get("mice",[])}
        active = {}
        for m in obs.get("mice",[]):
            mid=m["id"]
            c=by_id.get(mid,{})
            kind=next((i for i,k in enumerate(("path","target","heal","facing"),1) if k in c and (k!="path" or "target" not in c)),0)
            entries = self.entries.get(mid,deque(maxlen=4))
            entries.append((obs["turnNo"],tuple(m["position"]),kind,NAME_TO_DIR.get(c.get("facing",m.get("facing")),0)))
            active[mid]=entries
        self.entries=active
