"""Neural Agent wrapper: runs BC/PPO DatsTransformerPolicy on RTX 4080 (~2ms/turn) with safe Macro-Action executor."""
from __future__ import annotations
import pathlib
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch

from agents.beam_agent import MacroCandidate, WaveSyncBeamAgent
from ml.features import MAX_CANDS, MAX_ENEMIES, extract_entity_features
from ml.model import DatsTransformerPolicy
from sim.constants import CELL_SPAWN, DASH_BOOST_BONUS, DIR_NAMES, NAME_TO_DIR, RECALL_MAX_ALIVE, mouse_speed, mouse_dash_range, dash_target_reach
from sim.pathfinder import build_safe_step_with_facing, find_path


class NeuralTransformerAgent(WaveSyncBeamAgent):
    """Executes trained BC/PPO Entity+Ego-Grid Transformer on CUDA with 100% valid pathfinding & MAPF."""

    name = "neural_transformer"

    def __init__(self, ckpt_path: str | pathlib.Path, params: Optional[Dict[str, Any]] = None, deterministic: bool = True) -> None:
        super().__init__(params)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        d_model = int(ckpt.get("d_model", 192))
        nhead = int(ckpt.get("nhead", 6))
        num_layers = int(ckpt.get("num_layers", 4))
        self.model = DatsTransformerPolicy(d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=0.0).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.deterministic = deterministic
        self.independent = bool((params or {}).get("independent", False))

    def policy_candidates(self, mouse, frontiers):
        cands = self._gather_candidates_for_mouse(mouse, set(), frontiers)
        if self.params.get("delivery_targets") and len(cands) > MAX_CANDS:
            # The beam appends the known exit (or centre waypoint) after ranked loot.
            last = cands[-1]
            if last.kind == "exit" or (last.x, last.y) == self.mem.center_est:
                return cands[:MAX_CANDS - 1] + [last]
        return cands[:MAX_CANDS]

    @torch.no_grad()
    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        round_id = obs.get("roundId", "")
        turn_no = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []
        if not mice:
            return {"roundId": round_id, "turnNo": turn_no, "mice": []}

        walkable_no_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=False)
        walkable_with_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=True)
        for (fx, fy) in self.mem.forbidden_cells:
            if self.mem.in_bounds(fx, fy):
                walkable_no_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0
                walkable_with_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0
        avoid = self.mem.get_active_trap_avoid_mask()
        threats = self.mem.build_enemy_dash_threats()
        frontiers = self.mem.get_frontiers(max_count=30)
        enemy_list = list(self.mem.enemies.values())[:MAX_ENEMIES]

        # Batch all live mice in ONE single RTX 4080 forward pass (~1.5 ms!)
        per_mouse_cands: List[List[MacroCandidate]] = []
        feats_list: List[dict] = []
        for m in mice:
            mid = m["id"]
            cands = self.policy_candidates(m, frontiers)
            per_mouse_cands.append(cands)
            can_dash = []
            for e in enemy_list:
                ok = (
                    int(m.get("dashCooldown", 0)) == 0
                    and int(e.get("immunityTurns", 0)) == 0
                    and mid in (e.get("seenBy") or [])
                    and abs(int(e["position"][0]) - int(m["position"][0]))
                    + abs(int(e["position"][1]) - int(m["position"][1])) <= dash_target_reach(m)
                )
                can_dash.append(ok)
            features = extract_entity_features(self.mem, m, [m] if self.independent else mice, cands, enemy_list, can_dash)
            if getattr(self, "solo_history", None) is not None:
                self.solo_history.encode(features, self.mem, m)
            feats_list.append(features)

        def _stack(k: str) -> torch.Tensor:
            return torch.from_numpy(np.stack([f[k] for f in feats_list])).to(self.device)

        logits, recall_logits, values = self.model(
            _stack("ego"), _stack("global"), _stack("allies"), _stack("ally_mask"),
            _stack("enemies"), _stack("enemy_mask"), _stack("cands"), _stack("cand_mask"),
            _stack("action_mask"),
        )

        # Squad recall decision
        turns_left = max(1, self.mem.max_turns - turn_no)
        if not self.independent and 0 < len(mice) <= RECALL_MAX_ALIVE and turns_left > 35:
            if float(torch.sigmoid(recall_logits.mean()).item()) > 0.65:
                return {"roundId": round_id, "turnNo": turn_no, "recall": True, "mice": []}

        if self.deterministic:
            chosen_acts = logits.argmax(dim=-1).cpu().tolist()
        else:
            probs = torch.softmax(logits, dim=-1)
            chosen_acts = torch.multinomial(probs, 1).squeeze(-1).cpu().tolist()

        self.pickup_wait_ids = set()
        cmds_by_id: Dict[str, dict] = {}
        reserved_ends: Set[Tuple[int, int]] = set()

        for m, act_idx, cands in zip(mice, chosen_acts, per_mouse_cands):
            if self.independent:
                reserved_ends.clear()
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = mouse_speed(m)
            in_spawn = (mx, my) in self.mem.spawn_cells or self.mem.get_cell(mx, my) == CELL_SPAWN
            w_mask = (walkable_with_spawn if in_spawn else walkable_no_spawn).copy()
            if self.mem.in_bounds(mx, my):
                w_mask[my - self.mem.oy, mx - self.mem.ox] = 1

            # Decode macro-action -> exact valid API command
            if act_idx < MAX_CANDS and act_idx < len(cands):
                c = cands[act_idx]
                if (self.params.get("delivery_targets") and (c.x, c.y) == (mx, my)
                        and c.kind in ("coin", "bag", "boots", "belt", "armor", "cap", "cheese")
                        and (mx, my) not in self.mem.ball_danger_cells):
                    self.pickup_wait_ids.add(mid)
                    cmds_by_id[mid] = {"id": mid}
                    continue
                tx, ty = self.mem.pick_subgoal_towards(mx, my, c.x, c.y, max_dist=95)
                raw = find_path(w_mask, avoid, (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=160)
                if raw is None:
                    raw = find_path(w_mask, np.zeros_like(avoid), (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=160)
                if raw:
                    world_path = [(px + self.mem.ox, py + self.mem.oy) for px, py in raw]
                    end_c = world_path[min(len(world_path), spd) - 1]
                    pref_f = self._choose_preferred_facing(end_c[0], end_c[1], threats)
                    step_l = build_safe_step_with_facing(
                        (mx - self.mem.ox, my - self.mem.oy),
                        [(px - self.mem.ox, py - self.mem.oy) for px, py in world_path],
                        spd, w_mask,
                        {(bx - self.mem.ox, by - self.mem.oy) for bx, by in self.mem.ball_danger_cells},
                        {(rx - self.mem.ox, ry - self.mem.oy) for rx, ry in reserved_ends},
                        prefer_facing_vec=pref_f,
                    )
                    step_pts = [[px + self.mem.ox, py + self.mem.oy] for px, py in step_l]
                    if step_pts:
                        reserved_ends.add((step_pts[-1][0], step_pts[-1][1]))
                        cmds_by_id[mid] = {"id": mid, "path": step_pts}
                        continue
            elif MAX_CANDS <= act_idx < MAX_CANDS + MAX_ENEMIES:
                ej = act_idx - MAX_CANDS
                if ej < len(enemy_list):
                    em = enemy_list[ej]
                    ex, ey = int(em["position"][0]), int(em["position"][1])
                    mf = NAME_TO_DIR.get(m.get("facing", "up"), 0)
                    fdx, fdy = self.mem.dir_vec(mf)
                    sx, sy = ex - fdx, ey - fdy
                    cheese = int(m.get("pocket", {}).get("cheese", 0))
                    base_r = mouse_dash_range(m)
                    max_r = base_r + (DASH_BOOST_BONUS if cheese > 0 else 0)
                    if self.mem.in_bounds(sx, sy) and w_mask[sy - self.mem.oy, sx - self.mem.ox] != 0:
                        dp = find_path(w_mask, avoid, (mx - self.mem.ox, my - self.mem.oy), (sx - self.mem.ox, sy - self.mem.oy), max_steps=max_r)
                        if dp is not None:
                            wpath = [[px + self.mem.ox, py + self.mem.oy] for px, py in dp]
                            cmd = {"id": mid, "target": str(em["id"]), "path": wpath + [[ex, ey]]}
                            if len(wpath) > base_r:
                                cmd["boost"] = True
                            reserved_ends.add((sx, sy))
                            cmds_by_id[mid] = cmd
                            continue
            elif MAX_CANDS + MAX_ENEMIES <= act_idx < MAX_CANDS + MAX_ENEMIES + 4:
                fd = act_idx - (MAX_CANDS + MAX_ENEMIES)
                cmds_by_id[mid] = {"id": mid, "facing": DIR_NAMES[fd]}
                reserved_ends.add((mx, my))
                continue
            elif MAX_CANDS + MAX_ENEMIES + 4 <= act_idx < MAX_CANDS + MAX_ENEMIES + 6:
                qty = act_idx - (MAX_CANDS + MAX_ENEMIES + 4) + 1
                cmds_by_id[mid] = {"id": mid, "heal": qty}
                reserved_ends.add((mx, my))
                continue

            reserved_ends.add((mx, my))

        self.mem.last_cmd_paths = {
            mid: [(int(p[0]), int(p[1])) for p in mc["path"]]
            for mid, mc in cmds_by_id.items()
            if mc.get("path")
        }
        return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}
