"""Use an exploration frontier reachable by a short walk after sustained lack of progress."""
import math

from agents.evac_scout import WaypointScoutAgent, corridor_route


class FrontierEscapeAgent(WaypointScoutAgent):
    name = "frontier_escape"

    def _reset_internal(self):
        super()._reset_internal()
        self._progress_by_mouse = {}

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        turn = self.mem.turn_no
        distance = math.dist(start, center)
        previous = self._progress_by_mouse.get(mid)
        if previous is None or turn-previous[0]>16 or math.dist(previous[1], start)>24:
            best, last_gain = distance, turn
        else:
            best,last_gain = previous[2:]
            if distance < best-3:
                best,last_gain = distance,turn
        self._progress_by_mouse[mid] = (turn,start,best,last_gain)
        if distance>42 and not self.mem.exit_cells and math.dist(target,center)<=8 and turn-last_gain>=16:
            path=corridor_route(self._world_grid,self._world_pen,*start,*target,*center,radius,
                                allow_own_spawn,hp_low_no_cap,140,float(self.cfg.get("escape_weight",0.6)),
                                information_weight=float(self.cfg.get("escape_information",0.7)))
            if path:
                self._commitments.pop(mid,None)
                return path
        return super()._plan_freespace(mid,start,target,allow_own_spawn,center,radius,
                                       hp_low_no_cap,soft_outer_r,unknown_cost_override)
