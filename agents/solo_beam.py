"""Independent beam teacher for each mouse, with persistent per-mouse state."""
from .base import BaseAgent
from .beam_agent import WaveSyncBeamAgent


class SoloBeamAgent(BaseAgent):
    name = "solo_beam"

    def __init__(self, params=None):
        super().__init__(params)
        self.brains = {}

    def make_brain(self):
        return WaveSyncBeamAgent({**self.params,"enable_recall":False})

    def act(self, obs):
        if self.mem.round_id != obs.get("roundId"):
            self.brains.clear()
        self.mem.update(obs)
        mice = obs.get("mice") or []
        self.brains = {m["id"]:self.brains[m["id"]] for m in mice if m["id"] in self.brains}
        result = []
        targets = {}
        for m in mice:
            mid = m["id"]
            if mid not in self.brains:
                self.brains[mid] = self.make_brain()
            brain = self.brains[mid]
            if hasattr(brain, "_patrol_dir") and brain.mem.round_id is None:
                import zlib
                brain._patrol_dir = 1 if zlib.crc32(str(mid).encode()) % 2 else -1
            local = dict(obs,mice=[m],moves=[v for v in obs.get("moves",[]) if v.get("mouseId")==mid],
                         enemy=[e for e in obs.get("enemy",[]) if mid in e.get("seenBy",[])])
            cmd = brain.act(local)
            result.extend(cmd["mice"])
            targets.update(brain.last_debug.get("targets",{}))
        result = self.finalize_commands(obs, result)
        by_id = {c["id"]: c for c in result}
        for m in mice:
            mid = m["id"]
            brain = self.brains[mid]
            if getattr(brain, "solo_history", None) is not None:
                commands = [by_id[mid]] if mid in by_id else []
                brain.solo_history.advance({"turnNo": obs["turnNo"], "mice": [m]}, {"mice": commands})
        for mid, brain in self.brains.items():
            path = by_id.get(mid, {}).get("path")
            brain.mem.last_cmd_paths = {mid: path} if path else {}
        self.last_debug = {"targets":targets}
        self.mem.last_cmd_paths = {c["id"]:c["path"] for c in result if "path" in c}
        return {"roundId":obs["roundId"],"turnNo":obs["turnNo"],"mice":result}


    def finalize_commands(self, obs, commands):
        return commands


class SoloRingHunter(SoloBeamAgent):
    """One independent perimeter hunter, memory and patrol direction per mouse."""
    name = "solo_ring_hunter"

    def make_brain(self):
        from .hydra_breaker import HydraBreakerAgent
        return HydraBreakerAgent({**self.params, "enable_recall":False,
                                  "breakthrough_min_mice_loaded":1})
