"""Explore an adjacent branch when sustained inward travel has stopped."""
import math

from agents.evac_scout import WaypointScoutAgent, corridor_route


class BranchEscapeAgent(WaypointScoutAgent):
    name = "branch_escape"

    def _reset_internal(self):
        super()._reset_internal()
        self._branch_search = {}

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        turn = self.mem.turn_no
        distance = math.dist(start, center)
        state = self._branch_search.get(mid)
        if state is None or turn - state["last"] > 15 or math.dist(start, state["pos"]) > 24:
            state = {"best":distance,"since":turn,"until":turn,"side":0}
            self._branch_search[mid] = state
        state.update(last=turn,pos=start)
        if distance < state["best"]-4:
            state.update(best=distance,since=turn,until=turn,side=0)
        if (distance > 42 and not self.mem.exit_cells and math.dist(target,center) <= 8
                and turn-state["since"] >= 16):
            if turn >= state["until"]:
                # Start with the side that offers a reachable corridor toward the
                # new sector. Alternate after a completed attempt without a gain.
                rx, ry = (start[0]-center[0])/distance, (start[1]-center[1])/distance
                options=[]
                for side in (-1,1):
                    if side==state["side"]:
                        continue
                    outward=min(38,max(0,radius-distance-10))
                    tx = max(1,min(self._W-2,round(start[0]+outward*rx-64*side*ry)))
                    ty = max(1,min(self._H-2,round(start[1]+outward*ry+64*side*rx)))
                    path = corridor_route(self._world_grid,self._world_pen,*start,tx,ty,*center,
                                          radius,allow_own_spawn,hp_low_no_cap,72,3.0)
                    if path:
                        gain=math.dist(start,(tx,ty))-math.dist(path[-1],(tx,ty))
                        options.append((gain,side,(tx,ty)))
                if options:
                    _,side,goal=max(options)
                    state.update(side=side,goal=goal,until=turn+22)
                    self._commitments.pop(mid,None)
            if turn < state["until"] and math.dist(start,state["goal"])>6:
                target=state["goal"]
            elif turn < state["until"]:
                # Try the center from the newly reached branch.
                state.update(best=distance,since=turn,until=turn)
        return super()._plan_freespace(mid,start,target,allow_own_spawn,center,radius,
                                       hp_low_no_cap,soft_outer_r,unknown_cost_override)
