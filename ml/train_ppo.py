"""High-Throughput Multi-Process VecEnv + Batched RTX 4080 Self-Play PPO League Trainer.

Architecture (inspired by Sample Factory / PufferLib / Orbit Wars):
- `num_workers = 12` parallel CPU environment processes run calibrated circular labyrinths simultaneously!
- Every arena lobby includes:
    1) `ppo_agent`      (current policy — learns!)
    2) `ppo_self_copy`  (EXACT SELF-PLAY COPY of current agent — ALSO contributes transitions -> 2x samples!)
    3) `ppo_best_copy`  (historical best PPO snapshot — prevents cyclic forgetting!)
    4) 3 diverse league opponents (Class-B Centralized Squad, Assassin Pack, Center Camper, Tank, Greedy, Beam)
- Batched CUDA BF16 inference in the main process serves ALL 12 parallel games in 1 single GPU forward pass!
- Large BF16 PPO mini-batch updates (6 epochs x 512 batch size on ~25k-45k samples) saturate RTX 4080!
- Trains until true plateau with ReduceLROnPlateau (no epoch cap), streams live curves + calibrated replays to vis/!
"""
from __future__ import annotations
import copy
import datetime
import json
import multiprocessing as mp
import pathlib
import random
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.muon import MatrixMuon
from agents.archetypes import ARCHETYPE_CONFIGS, create_agent
from agents.beam_agent import WaveSyncBeamAgent
from agents.squad_agent import CentralizedSquadAgent
from ml.event_reward import route_proximity
from ml.features import MAX_CANDS, MAX_ENEMIES, extract_entity_features
from ml.model import DatsTransformerPolicy
from sim.constants import (
    dash_target_reach,
    CELL_SPAWN,
    DASH_BOOST_BONUS,
    DIR_NAMES,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
    mouse_dash_range,
)
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config
from sim.pathfinder import build_safe_step_with_facing, find_path

STATE_DIR = ROOT / "vis" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = ROOT / "ml" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LEAGUE_POOL = [
    "hydra_pack_breakthrough",
    "hydra_pack_pure",
    "centralized_squad",
    "assassin_pack",
    "center_camper_ganker",
    "wave_sync_beam",
    "tank_survivor",
    "greedy_farmer",
    "ring_sweeper",
    "explorer_rusher",
]


def _update_vis_ml(stage: str, ppo_hist: list, new_logs: list) -> None:
    p = STATE_DIR / "ml_metrics.json"
    prev = {}
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    bc_hist = prev.get("bc_history") or []
    old_logs = prev.get("logs") or []
    merged_logs = (old_logs + new_logs)[-80:]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "stage": stage,
        "bc_history": bc_hist[-200:],
        "ppo_history": ppo_hist[-400:],
        "logs": merged_logs,
        "updated_at": datetime.datetime.now().isoformat(),
    }, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def _movement_context(helper):
    mem = helper.mem
    return (mem.get_walkable_mask(allow_unknown=True, allow_spawn=False),
            mem.get_walkable_mask(allow_unknown=True, allow_spawn=True),
            mem.get_active_trap_avoid_mask(), mem.build_enemy_dash_threats())


def _decode_team_cmd(
    helper: WaveSyncBeamAgent,
    obs: dict,
    mice: List[dict],
    acts: List[int],
    per_mouse_cands: List[list],
    enemy_list: List[dict],
    do_recall: bool,
    movement_context=None,
) -> dict:
    mem = helper.mem
    round_id = obs.get("roundId", "")
    turn_no = int(obs.get("turnNo", 0))
    if do_recall and 0 < len(mice) <= RECALL_MAX_ALIVE and (mem.max_turns - turn_no) > 35:
        return {"roundId": round_id, "turnNo": turn_no, "recall": True, "mice": []}

    walkable_no_spawn, walkable_with_spawn, avoid, threats = (
        _movement_context(helper) if movement_context is None else movement_context
    )

    cmds_by_id: Dict[str, dict] = {}
    reserved_ends = set()

    for m, act_idx, cands in zip(mice, acts, per_mouse_cands):
        mid = m["id"]
        mx, my = int(m["position"][0]), int(m["position"][1])
        spd = mouse_speed(m)
        in_spawn = (mx, my) in mem.spawn_cells or mem.get_cell(mx, my) == CELL_SPAWN
        w_mask = (walkable_with_spawn if in_spawn else walkable_no_spawn).copy()
        if mem.in_bounds(mx, my):
            w_mask[my - mem.oy, mx - mem.ox] = 1

        if act_idx < MAX_CANDS and act_idx < len(cands):
            c = cands[act_idx]
            tx, ty = mem.pick_subgoal_towards(mx, my, c.x, c.y, max_dist=85)
            raw = find_path(w_mask, avoid, (mx - mem.ox, my - mem.oy), (tx - mem.ox, ty - mem.oy), max_steps=140)
            if raw is None:
                raw = find_path(w_mask, np.zeros_like(avoid), (mx - mem.ox, my - mem.oy), (tx - mem.ox, ty - mem.oy), max_steps=140)
            if raw:
                world_path = [(px + mem.ox, py + mem.oy) for px, py in raw]
                end_c = world_path[min(len(world_path), spd) - 1]
                pref_f = helper._choose_preferred_facing(end_c[0], end_c[1], threats)
                step_l = build_safe_step_with_facing(
                    (mx - mem.ox, my - mem.oy),
                    [(px - mem.ox, py - mem.oy) for px, py in world_path],
                    spd, w_mask,
                    {(bx - mem.ox, by - mem.oy) for bx, by in mem.ball_danger_cells},
                    {(rx - mem.ox, ry - mem.oy) for rx, ry in reserved_ends},
                    prefer_facing_vec=pref_f,
                )
                step_pts = [[px + mem.ox, py + mem.oy] for px, py in step_l]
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
                fdx, fdy = mem.dir_vec(mf)
                sx, sy = ex - fdx, ey - fdy
                cheese = int(m.get("pocket", {}).get("cheese", 0))
                base_r = mouse_dash_range(m)
                max_r = base_r + (DASH_BOOST_BONUS if cheese > 0 else 0)
                if mem.in_bounds(sx, sy) and w_mask[sy - mem.oy, sx - mem.ox] != 0:
                    dp = find_path(w_mask, avoid, (mx - mem.ox, my - mem.oy), (sx - mem.ox, sy - mem.oy), max_steps=max_r)
                    if dp is not None:
                        wpath = [[px + mem.ox, py + mem.oy] for px, py in dp]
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

    return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}


def _reward_state(eng: GameEngine, tid: str, route_reward: bool = False) -> tuple[float, float]:
    team = eng.teams[tid]
    if eng.finished:
        return float(team.score), 0.0
    # Cargo has provisional value. Dropping it reverses the earlier pickup credit.
    potential = 0.0
    for m in team.mice:
        if m.alive:
            if route_reward:
                distance = eng.maze.dist_to_exit[m.y, m.x]
                proximity = route_proximity(distance)
            else:
                distance = abs(m.x - eng.maze.cx) + abs(m.y - eng.maze.cy)
                proximity = max(0.0, 1.0 - distance / (2 * eng.maze.radius))
            potential += m.coins * (1.0 + 3.0 * proximity) + 0.004 * m.hp
    return float(team.score), potential


def _shaped_reward(previous, current, gamma=0.99):
    score, potential = current
    old_score, old_potential = previous
    return (score - old_score + gamma * potential - old_potential) / 100.0


def _extract_neural_team_batch(helper: WaveSyncBeamAgent, obs: dict):
    helper.mem.update(obs)
    mice = obs.get("mice") or []
    if not mice:
        return [], [], [], []
    frontiers = helper.mem.get_frontiers(max_count=26)
    enemy_list = list(helper.mem.enemies.values())[:MAX_ENEMIES]
    per_cands = []
    feats = []
    for m in mice:
        mid = m["id"]
        cands = helper._gather_candidates_for_mouse(m, set(), frontiers)[:MAX_CANDS]
        per_cands.append(cands)
        can_dash = [
            int(m.get("dashCooldown", 0)) == 0
            and int(e.get("immunityTurns", 0)) == 0
            and mid in (e.get("seenBy") or [])
            and abs(int(e["position"][0]) - int(m["position"][0]))
            + abs(int(e["position"][1]) - int(m["position"][1])) <= dash_target_reach(m)
            for e in enemy_list
        ]
        feats.append(extract_entity_features(helper.mem, m, mice, cands, enemy_list, can_dash))
    return mice, feats, per_cands, enemy_list


def _env_worker(worker_id: int, conn, ep_turns: int):
    """Persistent CPU worker holding 1 calibrated circular-labyrinth match with Self-Play copy + League opponents!"""
    rng = random.Random(10000 + worker_id * 997)
    eng = None
    helpers = {}
    opps = {}
    prev_reward_state = {}
    cached = {}
    record_replay = False
    vis_frames = []

    def _reset(seed: int, rec: bool):
        nonlocal eng, helpers, opps, prev_reward_state, cached, record_replay, vis_frames
        r_loc = random.Random(seed)
        cfg = random_maze_config(r_loc, scale="small")
        cfg.max_turns = ep_turns

        # Lobby of 6 teams: ppo_agent + ppo_self_copy (EXACT COPY!) + ppo_best_copy + 3 league bots!
        opp_names = r_loc.sample(LEAGUE_POOL, k=3)
        team_ids = ["ppo_agent", "ppo_self_copy", "ppo_best_copy"] + [f"opp{k}_{n}" for k, n in enumerate(opp_names)]

        helpers = {
            "ppo_agent": WaveSyncBeamAgent(),
            "ppo_self_copy": WaveSyncBeamAgent(),
            "ppo_best_copy": WaveSyncBeamAgent(),
        }
        opps = {}
        for tid, n in zip(team_ids[3:], opp_names):
            opps[tid] = CentralizedSquadAgent() if n == "centralized_squad" else create_agent(n)

        eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"ppo-w{worker_id}-s{seed}")
        prev_reward_state = {tid: _reward_state(eng,tid) for tid in ("ppo_agent","ppo_self_copy")}
        record_replay = rec
        vis_frames = [eng.get_full_frame_for_vis("ppo_agent")] if rec else []
        return _prepare_obs()

    def _prepare_obs():
        nonlocal cached
        cached = {}
        payload = {}
        for tid in ("ppo_agent", "ppo_self_copy", "ppo_best_copy"):
            obs = eng.get_observation(tid)
            mice, feats, per_cands, enemy_list = _extract_neural_team_batch(helpers[tid], obs)
            cached[tid] = (obs, mice, per_cands, enemy_list)
            payload[tid] = feats
        return payload

    while True:
        msg = conn.recv()
        cmd = msg[0]
        if cmd == "close":
            conn.close()
            return
        elif cmd == "reset":
            _, seed, rec = msg
            payload = _reset(seed, rec)
            conn.send(("obs", payload))
        elif cmd == "step":
            _, actions_by_tid = msg
            cmds = {}
            for tid in ("ppo_agent", "ppo_self_copy", "ppo_best_copy"):
                obs, mice, per_cands, enemy_list = cached[tid]
                acts, do_rec = actions_by_tid[tid]
                if mice:
                    cmds[tid] = _decode_team_cmd(helpers[tid], obs, mice, acts, per_cands, enemy_list, do_rec)
                else:
                    cmds[tid] = {"roundId": obs.get("roundId", ""), "turnNo": obs.get("turnNo", 0), "mice": []}
            for tid, op in opps.items():
                cmds[tid] = op.act(eng.get_observation(tid))

            done = eng.step(cmds)
            if record_replay:
                vis_frames.append(eng.get_full_frame_for_vis("ppo_agent"))

            rews = {}
            for tid in ("ppo_agent", "ppo_self_copy"):
                current = _reward_state(eng, tid)
                rews[tid] = _shaped_reward(prev_reward_state[tid], current)
                prev_reward_state[tid] = current

            info = None
            if done:
                st = eng.get_standings()
                my_r = next(r for r in st if r["team_id"] == "ppo_agent")
                cp_r = next(r for r in st if r["team_id"] == "ppo_self_copy")
                info = {
                    "score": my_r["score"],
                    "self_copy_score": cp_r["score"],
                    "rank": my_r["rank"],
                    "won": 1.0 if my_r["rank"] == 1 else 0.0,
                    "kills": my_r["kills"],
                    "losses": my_r["losses"],
                    "replay": {
                        "exp_id": f"PPO_SelfPlay_sc{my_r['score']}",
                        "focus_team": "ppo_agent",
                        "map": eng.get_static_map_for_vis(),
                        "frames": vis_frames,
                    } if record_replay else None,
                }
                next_payload = None
            else:
                next_payload = _prepare_obs()

            conn.send(("step_res", rews, done, next_payload, info))


def _stack_feats_to_gpu(feats_list: List[dict], device: torch.device):
    return (
        torch.from_numpy(np.stack([f["ego"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["global"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["allies"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["ally_mask"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["enemies"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["enemy_mask"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["cands"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["cand_mask"] for f in feats_list])).to(device, non_blocking=True),
        torch.from_numpy(np.stack([f["action_mask"] for f in feats_list])).to(device, non_blocking=True),
    )


def train_ppo_parallel(
    num_workers: int = 12,
    ep_turns: int = 240,
    max_updates: int = 10000,
    ppo_epochs: int = 6,
    batch_size: int = 512,
    lr: float = 1.5e-4,
    min_lr: float = 1e-6,
    lr_patience: int = 10,
    early_stop_patience: int = 30,
    d_model: int = 256,
    nhead: int = 8,
    num_layers: int = 6,
) -> pathlib.Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = DatsTransformerPolicy(d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=0.05).to(device)
    best_model = copy.deepcopy(model).eval()

    # Load previous PPO or BC checkpoint if shapes match
    ppo_ckpt = CKPT_DIR / "ppo_transformer_best.pt"
    bc_ckpt = CKPT_DIR / "bc_transformer_v1.pt"
    init_msg = f"Init {sum(p.numel() for p in model.parameters())/1e6:.2f}M Transformer (d={d_model}, L={num_layers}) | {num_workers} parallel sims + Self-Play copy on {device}"
    for cand_p in (ppo_ckpt, bc_ckpt):
        if cand_p.exists():
            try:
                ck = torch.load(str(cand_p), map_location=device, weights_only=True)
                model.load_state_dict(ck["model"])
                best_model.load_state_dict(ck["model"])
                init_msg += f" | Loaded {cand_p.name}"
                break
            except Exception:
                pass

    opt = MatrixMuon(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=lr_patience, min_lr=min_lr
    )

    ppo_hist: List[dict] = []
    _update_vis_ml("ppo_parallel_selfplay", ppo_hist, [f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {init_msg}"])
    print(init_msg, flush=True)

    # Spawn 12 parallel calibrated sim workers
    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for wid in range(num_workers):
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_env_worker, args=(wid, child_c, ep_turns), daemon=True)
        p.start()
        conns.append(parent_c)
        procs.append(p)

    best_score = -1e9
    no_improve = 0
    rng = random.Random(2026)

    try:
        for upd in range(1, max_updates + 1):
            t_roll = time.perf_counter()
            model.eval()
            best_model.eval()

            # Reset all 12 parallel environments simultaneously (worker 0 records replay for LEFT HTML panel!)
            cur_obs = []
            for wid, c in enumerate(conns):
                c.send(("reset", rng.randint(10_000, 9_999_999), wid == 0))
            for c in conns:
                _, payload = c.recv()
                cur_obs.append(payload)

            # Per-(worker, team) rollout storage for clean GAE
            traj_feats: Dict[Tuple[int, str], List[dict]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}
            traj_acts: Dict[Tuple[int, str], List[int]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}
            traj_logp: Dict[Tuple[int, str], List[float]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}
            traj_vals: Dict[Tuple[int, str], List[float]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}
            traj_rews: Dict[Tuple[int, str], List[float]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}
            traj_dones: Dict[Tuple[int, str], List[float]] = {(w, t): [] for w in range(num_workers) for t in ("ppo_agent", "ppo_self_copy")}

            ep_scores, ep_copy_scores, ep_wins, ep_kills, ep_losses = [], [], [], [], []
            latest_replay = None
            active_w = [True] * num_workers

            for step_i in range(ep_turns):
                # 1. Batch ALL mice from ppo_agent + ppo_self_copy across ALL 12 parallel envs into ONE RTX 4080 call!
                cur_batch_feats = []
                cur_slices: List[Tuple[int, str, int, int]] = []
                best_batch_feats = []
                best_slices: List[Tuple[int, int, int]] = []

                for w in range(num_workers):
                    if not active_w[w]:
                        continue
                    for tid in ("ppo_agent", "ppo_self_copy"):
                        fl = cur_obs[w][tid]
                        s0 = len(cur_batch_feats)
                        cur_batch_feats.extend(fl)
                        cur_slices.append((w, tid, s0, len(cur_batch_feats)))
                    fl_b = cur_obs[w]["ppo_best_copy"]
                    b0 = len(best_batch_feats)
                    best_batch_feats.extend(fl_b)
                    best_slices.append((w, b0, len(best_batch_feats)))

                # Single Batched GPU Forward for current policy (agent + self-copy!)
                actions_for_workers: List[Dict[str, Tuple[List[int], bool]]] = [
                    {"ppo_agent": ([], False), "ppo_self_copy": ([], False), "ppo_best_copy": ([], False)}
                    for _ in range(num_workers)
                ]
                step_meta: Dict[Tuple[int, str], Tuple[List[dict], List[int], List[float], List[float]]] = {}

                if cur_batch_feats:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits, rec_log, vals = model(*_stack_feats_to_gpu(cur_batch_feats, device))
                        dist = torch.distributions.Categorical(logits=logits.float())
                        a_all = dist.sample()
                        lp_all = dist.log_prob(a_all)
                    a_py = a_all.cpu().tolist()
                    lp_py = lp_all.cpu().tolist()
                    v_py = vals.float().cpu().tolist()
                    rec_py = torch.sigmoid(rec_log.float()).cpu().tolist()

                    for w, tid, s0, s1 in cur_slices:
                        if s1 > s0:
                            a_sl = a_py[s0:s1]
                            do_rec = (sum(rec_py[s0:s1]) / (s1 - s0)) > 0.72
                            actions_for_workers[w][tid] = (a_sl, do_rec)
                            step_meta[(w, tid)] = (cur_batch_feats[s0:s1], a_sl, lp_py[s0:s1], v_py[s0:s1])

                if best_batch_feats:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        b_logits, b_rec, _ = best_model(*_stack_feats_to_gpu(best_batch_feats, device))
                        b_a = torch.distributions.Categorical(logits=b_logits.float()).sample().cpu().tolist()
                        b_rec_py = torch.sigmoid(b_rec.float()).cpu().tolist()
                    for w, b0, b1 in best_slices:
                        if b1 > b0:
                            actions_for_workers[w]["ppo_best_copy"] = (b_a[b0:b1], (sum(b_rec_py[b0:b1]) / (b1 - b0)) > 0.72)

                # Step all 12 parallel environments simultaneously!
                for w in range(num_workers):
                    if active_w[w]:
                        conns[w].send(("step", actions_for_workers[w]))

                any_active = False
                for w in range(num_workers):
                    if not active_w[w]:
                        continue
                    _, rews, done, next_pl, info = conns[w].recv()
                    for tid in ("ppo_agent", "ppo_self_copy"):
                        if (w, tid) in step_meta:
                            fl, al, lpl, vl = step_meta[(w, tid)]
                            r_each = rews[tid] / max(1, len(al))
                            traj_feats[(w, tid)].extend(fl)
                            traj_acts[(w, tid)].extend(al)
                            traj_logp[(w, tid)].extend(lpl)
                            traj_vals[(w, tid)].extend(vl)
                            traj_rews[(w, tid)].extend([r_each] * len(al))
                            traj_dones[(w, tid)].extend([float(done)] * len(al))
                    if done:
                        active_w[w] = False
                        if info:
                            ep_scores.append(info["score"])
                            ep_copy_scores.append(info["self_copy_score"])
                            ep_wins.append(info["won"])
                            ep_kills.append(info["kills"])
                            ep_losses.append(info["losses"])
                            if info.get("replay") is not None:
                                latest_replay = info["replay"]
                    else:
                        cur_obs[w] = next_pl
                        any_active = True
                if not any_active:
                    break

            roll_dt = time.perf_counter() - t_roll

            # Compute GAE per (worker, team) trajectory independently (no cross-episode leakage!)
            all_feats, all_acts, all_logp, all_adv, all_ret = [], [], [], [], []
            gamma, lam = 0.99, 0.95
            for key in traj_acts:
                acts_k = traj_acts[key]
                n_k = len(acts_k)
                if n_k < 8:
                    continue
                vals_k = traj_vals[key]
                rews_k = traj_rews[key]
                dones_k = traj_dones[key]
                adv_k = np.zeros(n_k, dtype=np.float32)
                last_gae = 0.0
                for t in reversed(range(n_k)):
                    nv = 0.0 if (t == n_k - 1 or dones_k[t] > 0.5) else vals_k[t + 1]
                    nt = 1.0 - dones_k[t]
                    delta = rews_k[t] + gamma * nv * nt - vals_k[t]
                    last_gae = delta + gamma * lam * nt * last_gae
                    adv_k[t] = last_gae
                ret_k = adv_k + np.array(vals_k, dtype=np.float32)
                all_feats.extend(traj_feats[key])
                all_acts.extend(acts_k)
                all_logp.extend(traj_logp[key])
                all_adv.append(adv_k)
                all_ret.append(ret_k)

            N = len(all_acts)
            if N < batch_size:
                continue

            adv_np = np.concatenate(all_adv)
            adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
            ret_np = np.concatenate(all_ret)
            acts_np = np.array(all_acts, dtype=np.int64)
            old_lp_np = np.array(all_logp, dtype=np.float32)

            # Move entire rollout once onto RTX 4080 VRAM (~100-200 MB) for ultra-fast GPU PPO epochs!
            t_gpu = time.perf_counter()
            gpu_tensors = _stack_feats_to_gpu(all_feats, device)
            acts_g = torch.from_numpy(acts_np).to(device)
            old_lp_g = torch.from_numpy(old_lp_np).to(device)
            adv_g = torch.from_numpy(adv_np).to(device)
            ret_g = torch.from_numpy(ret_np).to(device)

            model.train()
            tot_ent = 0.0
            tot_kl = 0.0
            nb = 0
            for _ in range(ppo_epochs):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, batch_size):
                    idx = perm[s:s + batch_size]
                    mb = tuple(t[idx] for t in gpu_tensors)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits, _, v_pred = model(*mb)
                        dist = torch.distributions.Categorical(logits=logits.float())
                        new_lp = dist.log_prob(acts_g[idx])
                        log_ratio = new_lp - old_lp_g[idx]
                        ratio = torch.exp(log_ratio)
                        s1 = ratio * adv_g[idx]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_g[idx]
                        pol_loss = -torch.min(s1, s2).mean()
                        val_loss = F.mse_loss(v_pred.float(), ret_g[idx])
                        ent = dist.entropy().mean()
                        loss = pol_loss + 0.5 * val_loss - 0.015 * ent

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                    opt.step()
                    tot_ent += float(ent.item())
                    tot_kl += float(((ratio - 1.0) - log_ratio).mean().item())
                    nb += 1

            gpu_dt = time.perf_counter() - t_gpu
            mean_sc = float(np.mean(ep_scores)) if ep_scores else 0.0
            copy_sc = float(np.mean(ep_copy_scores)) if ep_copy_scores else 0.0
            win_r = float(np.mean(ep_wins)) * 100.0 if ep_wins else 0.0
            avg_k = float(np.mean(ep_kills)) if ep_kills else 0.0
            avg_l = float(np.mean(ep_losses)) if ep_losses else 0.0

            sched.step(mean_sc)
            cur_lr = opt.param_groups[0]["lr"]

            if mean_sc > best_score:
                best_score = mean_sc
                no_improve = 0
                best_model.load_state_dict(model.state_dict())
                torch.save({
                    "model": model.state_dict(),
                    "d_model": d_model,
                    "nhead": nhead,
                    "num_layers": num_layers,
                    "mean_score": mean_sc,
                    "winrate": win_r,
                    "update": upd,
                }, ppo_ckpt)
            else:
                no_improve += 1

            ppo_hist.append({
                "upd": upd, "mean_score": round(mean_sc, 1), "self_copy": round(copy_sc, 1),
                "winrate": round(win_r, 1), "lr": cur_lr,
            })
            msg = (
                f"[PPO-12x u{upd:03d}] lr={cur_lr:.1e} sc={mean_sc:5.1f} (copy={copy_sc:5.1f} best={best_score:5.1f}) "
                f"win={win_r:4.0f}% K={avg_k:.1f} L={avg_l:.1f} ent={tot_ent/max(1,nb):.2f} N={N} "
                f"(roll={roll_dt:.1f}s gpu={gpu_dt:.2f}s)"
            )
            print(msg, flush=True)
            _update_vis_ml("ppo_12x_selfplay", ppo_hist, [msg])

            # Stream calibrated replay to LEFT panel so user sees realistic maps + PPO evolving live!
            if latest_replay is not None:
                sim_p = STATE_DIR / "sim_replay.json"
                tmp = sim_p.with_suffix(".tmp")
                tmp.write_text(json.dumps(latest_replay, separators=(",", ":")), encoding="utf-8")
                tmp.replace(sim_p)

            if no_improve >= early_stop_patience and cur_lr <= min_lr * 2.1:
                _update_vis_ml("ppo_plateau", ppo_hist, [f"[PPO PLATEAU] Converged u{upd}, best={best_score:.1f}"])
                break
    finally:
        for c in conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2)

    return ppo_ckpt


if __name__ == "__main__":
    train_ppo_parallel()
