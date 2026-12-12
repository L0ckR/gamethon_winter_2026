"""Continuous High-GPU Async Actor-Learner PPO + PPG Auxiliary Critic + KL-Anchor (ml/v3).

Fresh-Batch On-Policy PPO + Zero-Drift PPG Auxiliary Critic architecture:
1. N=14 parallel CPU rollout workers run 10-team `server_calibrated` matches (260 turns).
2. GPU Batch Inference Thread batches pending worker squad observations in BF16.
3. Policy Phase runs STRICTLY on-policy (4 epochs, 4x on-GPU rotation) once >= 2,048 fresh frames arrive.
   Zero stale `old_lp` policy gradients!
4. Between fresh batches, GPU runs Phasic Policy Gradient (PPG) auxiliary critic + policy-clone updates
   against a lock-free `ppg_anchor` snapshot (`0.5 * SmoothL1(V) + 1.5 * KL(pi || pi_anchor) + 0.05 * CE_synth`)
   so RTX 4080 SUPER stays busy without drifting the actor!
5. Decaying KL-anchor to BC v3 (`0.15 -> 0.06`, paced by real PPO updates) + atomic checkpoint saves.
"""
from __future__ import annotations

import datetime
import json
import multiprocessing as mp
import os
import pathlib
import queue
import random
import sys
import threading
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from ml.v3.action_space import MAX_ENEMIES, MAX_LOOT, MAX_MICE, NUM_MACROS, build_squad_context, decode_squad_actions, recall_logit_offset
from ml.v3.features import EGO_C, ENEMY_DIM, GRID_SIZE, LOOT_DIM, MOUSE_DIM, MouseHistoryTracker, extract_squad_features
from ml.v3.model import GigaSquadTransformer
from ml.v3.reward import SquadRewardTracker
from ml.v3.train_bc_v3 import _gpu_rotate_batch
from sim.engine import GameEngine
from ml.v3.server_profile import LOCAL_TEAMS, ROUND_TURNS, arena, decoder

CKPT_DIR = ROOT / "ml" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR = ROOT / "vis" / "state"
SYNTH_PATH = ROOT / "ml" / "v3" / "data" / "synth_tactical.pt"

RL_OPP_POOL = [
    "center_convoy",
    "peek_convoy",
    "fan_convoy",
    "center_runner_pure",
    "center_camper_ganker",
    "assassin_pack",
    "hydra_pack_pure",
    "solo_ring_hunter",
    "ring_sweeper",
    "explorer_rusher",
    "greedy_farmer",
    "tank_survivor",
    "wave_sync_beam",
    "adaptive_hybrid",
    "centralized_squad",
]


def _worker_loop(
    wid: int,
    req_q: mp.Queue,
    resp_q: mp.Queue,
    traj_q: mp.Queue,
    pfsp_shared: mp.Array,
    ep_turns: int,
):
    rng = random.Random(10000 + wid * 97)
    opp_n = len(RL_OPP_POOL)

    while True:
        seed = rng.randint(10_000, 99_999_999)
        cfg = arena(rng, ep_turns)

        weights = [max(0.05, float(pfsp_shared[i])) for i in range(opp_n)]
        opps_pick = rng.choices(RL_OPP_POOL, weights=weights, k=LOCAL_TEAMS - 3)
        team_ids = ["rl_agent", "rl_self", "rl_best"] + [f"opp{i}_{n}" for i, n in enumerate(opps_pick)]
        opps = {tid: create_agent(n) for tid, n in zip(team_ids[3:], opps_pick)}

        helpers = {t: decoder() for t in ("rl_agent", "rl_self", "rl_best")}
        hists = {t: MouseHistoryTracker() for t in ("rl_agent", "rl_self", "rl_best")}
        rew_tr = SquadRewardTracker(gamma=0.992)

        eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"rl3-w{wid}-s{seed}")
        for t in ("rl_agent", "rl_self"):
            rew_tr.reset_team(eng, t, 0)

        traj = {
            t: {"feats": [], "macros": [], "logp": [], "rec_act": [], "rec_lp": [], "val": [], "rew": [], "done": []}
            for t in ("rl_agent", "rl_self")
        }

        for _ in range(ep_turns):
            obs_map, ctx_map, feats_map, infer_tids = {}, {}, {}, []
            for tid in ("rl_agent", "rl_self", "rl_best"):
                o = eng.get_observation(tid)
                o.pop("_simMeta", None)
                obs_map[tid] = o
                hists[tid].update(o)
                ctx = build_squad_context(helpers[tid], o, update_helper=True)
                ctx_map[tid] = ctx
                if ctx.mice:
                    feats_map[tid] = extract_squad_features(helpers[tid], ctx, hists[tid])
                    feats_map[tid]["recall_offset"] = recall_logit_offset(ctx)
                    infer_tids.append(tid)

            acts_res = {}
            if infer_tids:
                req_q.put((wid, infer_tids, [feats_map[t] for t in infer_tids]))
                acts_res = resp_q.get()

            cmds, step_meta = {}, {}
            for tid in ("rl_agent", "rl_self", "rl_best"):
                ctx = ctx_map[tid]
                if not ctx.mice:
                    cmds[tid] = {"roundId": obs_map[tid].get("roundId", ""), "turnNo": obs_map[tid].get("turnNo", 0), "mice": []}
                    continue
                macs, lps, do_rec, r_lp, val = acts_res[tid]
                M = len(ctx.mice)
                cmds[tid] = decode_squad_actions(helpers[tid], obs_map[tid], ctx, macs[:M], bool(do_rec))
                if tid in ("rl_agent", "rl_self"):
                    step_meta[tid] = (feats_map[tid], macs, lps, int(do_rec), r_lp, val)

            for tid, op in opps.items():
                oo = eng.get_observation(tid)
                oo.pop("_simMeta", None)
                cmds[tid] = op.act(oo)

            done = eng.step(cmds)

            for tid in ("rl_agent", "rl_self"):
                if tid not in step_meta:
                    continue
                f, macs, lps, rec_i, r_lp, val = step_meta[tid]
                now_e = helpers[tid].mem.explored_count()
                quiet_t = int(obs_map[tid].get("turnNo", 0)) - getattr(helpers[tid], "_last_enemy_seen_turn", -999)
                eff_r = 16 if (getattr(helpers[tid], "quiet_explore", True) and quiet_t >= 10) else 6
                rw = rew_tr.step_reward(eng, tid, now_e, known_traps=helpers[tid].mem.traps, pack_radius=eff_r)
                tr = traj[tid]
                tr["feats"].append(f)
                tr["macros"].append(macs)
                tr["logp"].append(lps)
                tr["rec_act"].append(rec_i)
                tr["rec_lp"].append(r_lp)
                tr["val"].append(val)
                tr["rew"].append(rw)
                tr["done"].append(float(done))

            if done:
                break

        st = eng.get_standings()
        my_r = next(r for r in st if r["team_id"] == "rl_agent")
        cp_r = next(r for r in st if r["team_id"] == "rl_self")
        beat_stats = {}
        for r in st:
            if r["team_id"].startswith("opp"):
                oname = r["team_id"].split("_", 1)[1]
                beat_stats[oname] = 1.0 if my_r["score"] >= r["score"] else 0.0

        packed_trajs = []
        gamma, lam = 0.992, 0.95
        for tid in ("rl_agent", "rl_self"):
            tr = traj[tid]
            n_t = len(tr["rew"])
            if n_t < 8:
                continue
            vals = np.array(tr["val"], dtype=np.float32)
            rews = np.array(tr["rew"], dtype=np.float32)
            dones = np.array(tr["done"], dtype=np.float32)
            adv = np.zeros(n_t, dtype=np.float32)
            lg = 0.0
            for t in reversed(range(n_t)):
                nv = 0.0 if (t == n_t - 1 or dones[t] > 0.5) else vals[t + 1]
                nt = 1.0 - dones[t]
                lg = (rews[t] + gamma * nv * nt - vals[t]) + gamma * lam * nt * lg
                adv[t] = lg
            ret = adv + vals
            packed_trajs.append({
                "ego": np.stack([f["ego"] for f in tr["feats"]]),
                "mice": np.stack([f["mice"] for f in tr["feats"]]).astype(np.float16),
                "mouse_mask": np.stack([f["mouse_mask"] for f in tr["feats"]]),
                "enemies": np.stack([f["enemies"] for f in tr["feats"]]).astype(np.float16),
                "enemy_mask": np.stack([f["enemy_mask"] for f in tr["feats"]]),
                "loot": np.stack([f["loot"] for f in tr["feats"]]).astype(np.float16),
                "loot_mask": np.stack([f["loot_mask"] for f in tr["feats"]]),
                "action_mask": np.stack([f["action_mask"] for f in tr["feats"]]),
                "recall_legal": np.stack([f["recall_legal"] for f in tr["feats"]]),
                "recall_offset": np.array([f["recall_offset"] for f in tr["feats"]], dtype=np.float32),
                "macros": np.array(tr["macros"], dtype=np.int64),
                "logp": np.array(tr["logp"], dtype=np.float32),
                "rec_act": np.array(tr["rec_act"], dtype=np.float32),
                "rec_lp": np.array(tr["rec_lp"], dtype=np.float32),
                "adv": adv,
                "ret": ret,
            })

        ep_info = {
            "score": float(my_r["score"]),
            "copy_score": float(cp_r["score"]),
            "rank": int(my_r["rank"]),
            "won": 1.0 if my_r["rank"] == 1 else 0.0,
            "kills": float(my_r["kills"]),
            "losses": float(my_r["losses"]),
            "beat_stats": beat_stats,
        }
        traj_q.put((packed_trajs, ep_info))


class VramRingBuffer:
    """Preallocated rolling VRAM ring buffer (~1.1 GiB) with recency-biased sampling."""

    def __init__(self, cap: int, device: torch.device) -> None:
        self.cap = cap
        self.dev = device
        self.ptr = 0
        self.size = 0
        self.ego = torch.zeros((cap, MAX_MICE, EGO_C, GRID_SIZE, GRID_SIZE), dtype=torch.uint8, device=device)
        self.mice = torch.zeros((cap, MAX_MICE, MOUSE_DIM), dtype=torch.float16, device=device)
        self.mouse_mask = torch.zeros((cap, MAX_MICE), dtype=torch.bool, device=device)
        self.enemies = torch.zeros((cap, MAX_MICE, MAX_ENEMIES, ENEMY_DIM), dtype=torch.float16, device=device)
        self.enemy_mask = torch.zeros((cap, MAX_MICE, MAX_ENEMIES), dtype=torch.bool, device=device)
        self.loot = torch.zeros((cap, MAX_MICE, MAX_LOOT, LOOT_DIM), dtype=torch.float16, device=device)
        self.loot_mask = torch.zeros((cap, MAX_MICE, MAX_LOOT), dtype=torch.bool, device=device)
        self.action_mask = torch.zeros((cap, MAX_MICE, NUM_MACROS), dtype=torch.bool, device=device)
        self.recall_legal = torch.zeros((cap,), dtype=torch.bool, device=device)
        self.macros = torch.zeros((cap, MAX_MICE), dtype=torch.int64, device=device)
        self.logp = torch.zeros((cap, MAX_MICE), dtype=torch.float32, device=device)
        self.rec_act = torch.zeros((cap,), dtype=torch.float32, device=device)
        self.rec_lp = torch.zeros((cap,), dtype=torch.float32, device=device)
        self.adv = torch.zeros((cap,), dtype=torch.float32, device=device)
        self.ret = torch.zeros((cap,), dtype=torch.float32, device=device)

    def push_traj(self, tr: dict) -> int:
        n = int(tr["ego"].shape[0])
        if n == 0:
            return 0
        idx = (torch.arange(n, device=self.dev) + self.ptr) % self.cap
        for k in ("ego", "mice", "mouse_mask", "enemies", "enemy_mask", "loot", "loot_mask",
                  "action_mask", "recall_legal", "macros", "logp", "rec_act", "rec_lp", "adv", "ret"):
            getattr(self, k)[idx] = torch.from_numpy(tr[k]).to(self.dev, non_blocking=True)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)
        return n

    def sample_indices(self, batch_size: int, recent_window: int = 4096) -> torch.Tensor:
        if self.size <= recent_window:
            return torch.randint(0, self.size, (batch_size,), device=self.dev)
        n_rec = int(batch_size * 0.7)
        n_old = batch_size - n_rec
        rec_off = torch.randint(1, recent_window + 1, (n_rec,), device=self.dev)
        rec_idx = (self.ptr - rec_off) % self.cap
        if self.size < self.cap:
            old_idx = torch.randint(0, self.size, (n_old,), device=self.dev)
        else:
            old_idx = torch.randint(0, self.cap, (n_old,), device=self.dev)
        return torch.cat([rec_idx, old_idx], dim=0)


def _pack_fresh_to_gpu(fresh_trajs: List[dict], device: torch.device) -> dict:
    keys = (
        "ego", "mice", "mouse_mask", "enemies", "enemy_mask", "loot", "loot_mask",
        "action_mask", "recall_legal", "macros", "logp", "rec_act", "rec_lp", "adv", "ret", "recall_offset",
    )
    packed = {k: torch.from_numpy(np.concatenate([tr[k] for tr in fresh_trajs], axis=0)).to(device) for k in keys}
    adv = packed["adv"]
    packed["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    return packed


def _atomic_save(payload: dict, path: pathlib.Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp))
    tmp.replace(path)


def _update_vis_rl(ppo_hist: list, logs: list, run_name: str = "exp_050_giga_rl_v3") -> None:
    p = STATE_DIR / "ml_metrics.json"
    prev = {}
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "run": run_name,
        "stage": "rl_v3_async_running",
        "bc_history": (prev.get("bc_history") or [])[-200:],
        "ppo_history": ppo_hist[-400:],
        "logs": ((prev.get("logs") or []) + logs)[-80:],
        "updated_at": datetime.datetime.now().isoformat(),
    }, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def run_async_rl(
    bc_ckpt: pathlib.Path = CKPT_DIR / "giga_bc_v3.pt",
    best_ckpt: pathlib.Path | None = None,
    latest_ckpt: pathlib.Path | None = None,
    run_name: str = "exp_050_giga_rl_v3",
    num_workers: int = 4,
    ep_turns: int = ROUND_TURNS,
    ring_cap: int = 16384,
    min_ppo_frames: int = 2048,
    ppo_epochs: int = 4,
    max_aux_steps: int = 32,
    batch_size: int = 256,
    lr: float = 1.5e-5,
    aux_lr: float = 1.0e-5,
    min_lr: float = 2e-6,
    critic_warmup_updates: int = 4,
    init_kl_beta: float = 0.15,
    min_kl_beta: float = 0.06,
    target_kl: float = 0.015,
    use_muon: bool = True,
    update_limit: int | None = None,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for run_async_rl (CPU fallback disabled)")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(
        f"Async PPG-PPO RL starting on {torch.cuda.get_device_name(0)} | "
        f"workers={num_workers} min_ppo_frames={min_ppo_frames} ppo_epochs={ppo_epochs} ring_cap={ring_cap}",
        flush=True,
    )

    ck = torch.load(str(bc_ckpt), map_location=device, weights_only=True)
    kw = dict(
        d_model=int(ck.get("d_model", 384)),
        nhead=int(ck.get("nhead", 8)),
        local_layers=int(ck.get("local_layers", 4)),
        squad_layers=int(ck.get("squad_layers", 4)),
        dropout=0.05,
    )
    base_model = GigaSquadTransformer(**kw).to(device)
    base_model.load_state_dict(ck["model"])
    bc_ref = GigaSquadTransformer(**{**kw, "dropout": 0.0}).to(device).eval()
    bc_ref.load_state_dict(ck["model"])
    ppg_anchor = GigaSquadTransformer(**{**kw, "dropout": 0.0}).to(device).eval()
    ppg_anchor.load_state_dict(ck["model"])
    actor_model = GigaSquadTransformer(**{**kw, "dropout": 0.0}).to(device).eval()
    actor_model.load_state_dict(ck["model"])
    best_model = GigaSquadTransformer(**{**kw, "dropout": 0.0}).to(device).eval()

    best_score = -1e9
    best_path = best_ckpt or (CKPT_DIR / "giga_rl_v3_best.pt")
    latest_path = latest_ckpt or (CKPT_DIR / "giga_rl_v3_latest.pt")
    if best_path.exists():
        try:
            prev_best = torch.load(str(best_path), map_location=device, weights_only=True)
            best_score = float(prev_best.get("mean_score", -1e9))
            best_model.load_state_dict(prev_best["model"])
            print(f"Preserved existing best checkpoint (mean_score={best_score:.1f}) as self-play opponent", flush=True)
        except Exception as exc:
            print(f"Could not load existing best checkpoint ({exc}); starting best_model from BC", flush=True)
            best_model.load_state_dict(ck["model"])
    else:
        best_model.load_state_dict(ck["model"])

    # Use native CUDA BF16 + TF32 + SDPA in async RL (avoids Triton compile GIL lock against _infer_loop!)
    # Preserve perception from the starting RL snapshot while the squad
    # transformer, action heads and critic continue to adapt.
    for block in (base_model.ego_stem, base_model.ego_proj, base_model.mouse_proj,
                  base_model.enemy_proj, base_model.loot_proj, base_model.local_type_emb,
                  base_model.local_tf, base_model.local_norm):
        block.requires_grad_(False)
    train_model = base_model
    bc_ref_c = bc_ref

    ring = VramRingBuffer(cap=ring_cap, device=device)

    syn_gpu = None
    if SYNTH_PATH.exists():
        syn_raw = torch.load(str(SYNTH_PATH), weights_only=True)
        syn_gpu = {k: v.to(device) for k, v in syn_raw.items()}

    optimizer_cls = MatrixMuon if use_muon else torch.optim.AdamW
    opt = optimizer_cls(base_model.parameters(), lr=lr, weight_decay=1e-4)
    aux_opt = optimizer_cls(base_model.parameters(), lr=aux_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=60, min_lr=min_lr)

    # Keep the inference artifact compact. Learner snapshots also preserve both
    # Adam states and the LR schedule. BC remains the original fixed KL reference.
    resume_path = latest_path.with_name(latest_path.stem + "_learner.pt")
    saved_update = 0
    restored_pfsp = {}
    if resume_path.exists() or latest_path.exists():
        source = resume_path if resume_path.exists() else latest_path
        saved = torch.load(str(source), map_location="cpu", weights_only=True)
        if saved.get("run_name", run_name) != run_name:
            raise ValueError(f"Checkpoint belongs to another run: {source}")
        for policy in (base_model, actor_model, ppg_anchor):
            policy.load_state_dict(saved["model"])
        saved_update = int(saved["update"])
        if source == resume_path:
            opt.load_state_dict(saved["optimizer"])
            aux_opt.load_state_dict(saved["aux_optimizer"])
            # Original Muon pilot stored just the squad transformer group separately.
            pilot = saved.get("muon_optimizer")
            if pilot:
                if not use_muon:
                    raise ValueError("This checkpoint requires Muon")
                matrices = [p for n, p in base_model.named_parameters()
                            if p.requires_grad and p.ndim == 2 and n.startswith("squad_tf.")]
                for idx, param in zip(pilot["param_groups"][0]["params"], matrices, strict=True):
                    if idx in pilot["state"]:
                        opt.matrix_opt.state[param] = {
                            k: v.to(param.device) for k, v in pilot["state"][idx].items()
                        }
            sched.load_state_dict(saved["scheduler"])
            for pg in opt.param_groups:
                if pg["lr"] < 8e-6:
                    pg["lr"] = 8e-6
            restored_pfsp = saved.get("pfsp", {})
        print(f"Resumed {source} at update {saved_update}, optimizer restored={source == resume_path}", flush=True)
        del saved

    ctx = mp.get_context("spawn")
    req_q = ctx.Queue(maxsize=256)
    resp_qs = [ctx.Queue(maxsize=4) for _ in range(num_workers)]
    traj_q = ctx.Queue(maxsize=128)
    pfsp_shared = ctx.Array("d", [0.5] * len(RL_OPP_POOL))

    procs = []
    for wid in range(num_workers):
        p = ctx.Process(target=_worker_loop, args=(wid, req_q, resp_qs[wid], traj_q, pfsp_shared, ep_turns), daemon=True)
        p.start()
        procs.append(p)

    model_lock = threading.Lock()
    stop_flag = threading.Event()

    def _infer_loop():
        while not stop_flag.is_set():
            batch_reqs = []
            try:
                batch_reqs.append(req_q.get(timeout=0.05))
            except queue.Empty:
                continue
            while len(batch_reqs) < 32:
                try:
                    batch_reqs.append(req_q.get_nowait())
                except queue.Empty:
                    break

            cur_items, best_items = [], []
            for wid, tids, f_list in batch_reqs:
                for tid, f in zip(tids, f_list):
                    if tid == "rl_best":
                        best_items.append((wid, tid, f))
                    else:
                        cur_items.append((wid, tid, f))

            out_by_w = {wid: {} for wid, _, _ in batch_reqs}

            def _run_batch(mdl, items):
                if not items:
                    return
                ego = torch.from_numpy(np.stack([it[2]["ego"] for it in items])).to(device)
                mice = torch.from_numpy(np.stack([it[2]["mice"] for it in items])).to(device)
                mm = torch.from_numpy(np.stack([it[2]["mouse_mask"] for it in items])).to(device)
                en = torch.from_numpy(np.stack([it[2]["enemies"] for it in items])).to(device)
                em = torch.from_numpy(np.stack([it[2]["enemy_mask"] for it in items])).to(device)
                lt = torch.from_numpy(np.stack([it[2]["loot"] for it in items])).to(device)
                lm = torch.from_numpy(np.stack([it[2]["loot_mask"] for it in items])).to(device)
                am = torch.from_numpy(np.stack([it[2]["action_mask"] for it in items])).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, rec_l, val = mdl(ego, mice, mm, en, em, lt, lm, am)
                    dist = torch.distributions.Categorical(logits=logits.float())
                    macs = dist.sample()
                    lps = dist.log_prob(macs)
                    offsets = torch.tensor([it[2]["recall_offset"] for it in items], device=device)
                    legal = torch.as_tensor(np.stack([it[2]["recall_legal"] for it in items]),device=device)
                    r_dist = torch.distributions.Bernoulli(logits=rec_l.float() + offsets)
                    r_act = r_dist.sample() * legal
                    r_lp = r_dist.log_prob(r_act)
                mac_np = macs.cpu().numpy()
                lp_np = lps.cpu().numpy()
                r_act_l = r_act.cpu().tolist()
                r_lp_l = r_lp.cpu().tolist()
                val_l = val.float().cpu().tolist()
                for idx_i, (wid, tid, _) in enumerate(items):
                    out_by_w[wid][tid] = (
                        mac_np[idx_i].tolist(),
                        lp_np[idx_i].tolist(),
                        int(r_act_l[idx_i]),
                        float(r_lp_l[idx_i]),
                        float(val_l[idx_i]),
                    )

            with model_lock:
                _run_batch(actor_model, cur_items)
                _run_batch(best_model, best_items)

            for wid, _, _ in batch_reqs:
                resp_qs[wid].put(out_by_w[wid])

    inf_thread = threading.Thread(target=_infer_loop, daemon=True)
    inf_thread.start()

    ppo_hist = []
    metrics_path = STATE_DIR / "ml_metrics.json"
    if saved_update and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("run") == run_name:
            ppo_hist = [r for r in metrics.get("ppo_history", []) if r["upd"] <= saved_update]
            if source == latest_path and ppo_hist and ppo_hist[-1]["upd"] == saved_update:
                for group in opt.param_groups:
                    group["lr"] = ppo_hist[-1]["lr"]
    pfsp_wr = {n: restored_pfsp.get(n, 0.5) for n in RL_OPP_POOL}
    ep_scores, ep_copies, ep_wins, ep_kills, ep_losses = [], [], [], [], []
    upd = saved_update
    total_pushed = 0
    fresh_trajs: List[dict] = []
    fresh_frames = 0

    def _ingest_item(packed_trajs, ep_info) -> int:
        nonlocal fresh_frames
        ep_scores.append(ep_info["score"])
        ep_copies.append(ep_info["copy_score"])
        ep_wins.append(ep_info["won"])
        ep_kills.append(ep_info["kills"])
        ep_losses.append(ep_info["losses"])
        if len(ep_scores) > 24:
            del ep_scores[:-24]; del ep_copies[:-24]; del ep_wins[:-24]; del ep_kills[:-24]; del ep_losses[:-24]
        for oname, beat in ep_info["beat_stats"].items():
            if oname in pfsp_wr:
                pfsp_wr[oname] = 0.85 * pfsp_wr[oname] + 0.15 * beat
        for i_o, oname in enumerate(RL_OPP_POOL):
            pfsp_shared[i_o] = (1.0 - pfsp_wr[oname]) ** 2 + 0.15
        added = 0
        for tr in packed_trajs:
            n_f = int(tr["ego"].shape[0])
            if n_f > 0:
                fresh_trajs.append(tr)
                fresh_frames += n_f
                added += n_f
        return added

    try:
        while True:
            t_wait0 = time.perf_counter()
            aux_done = 0
            aux_kl_sum = 0.0
            is_warmup_next = (upd + 1) <= critic_warmup_updates

            # Phase 1: Collect >= min_ppo_frames fresh frames while running zero-drift PPG Aux updates
            while fresh_frames < min_ppo_frames:
                while True:
                    try:
                        pt, ei = traj_q.get_nowait()
                        _ingest_item(pt, ei)
                    except queue.Empty:
                        break
                if fresh_frames >= min_ppo_frames:
                    break

                if ring.size >= min_ppo_frames and aux_done < max_aux_steps and not is_warmup_next:
                    train_model.train()
                    idx = ring.sample_indices(batch_size)
                    rot_k = (upd + aux_done) % 4
                    ego_b, mice_b, en_b, lt_b = _gpu_rotate_batch(
                        ring.ego[idx], ring.mice[idx], ring.enemies[idx], ring.loot[idx], rot_k
                    )
                    mm_b = ring.mouse_mask[idx]
                    em_b = ring.enemy_mask[idx]
                    lm_b = ring.loot_mask[idx]
                    am_b = ring.action_mask[idx]
                    ret_b = ring.ret[idx]
                    mm_f = mm_b.float()
                    m_cnt = mm_f.sum(-1).clamp(min=1.0)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _, v_pred = train_model(
                            ego_b, mice_b.float(), mm_b, en_b.float(), em_b, lt_b.float(), lm_b, am_b
                        )
                        val_loss_a = F.smooth_l1_loss(v_pred.float(), ret_b, beta=2.0)
                        lp = F.log_softmax(logits.float(), dim=-1)
                        probs = lp.exp()
                        with torch.no_grad():
                            anc_logits, _, _ = ppg_anchor(
                                ego_b, mice_b.float(), mm_b, en_b.float(), em_b, lt_b.float(), lm_b, am_b
                            )
                            anc_lp = F.log_softmax(anc_logits.float(), dim=-1)
                        kl_clone = ((probs * (lp - anc_lp)).sum(-1) * mm_f).sum(-1).mean() / m_cnt.mean()
                        aux_loss = 0.5 * val_loss_a + 1.5 * kl_clone
                        if syn_gpu is not None:
                            s_idx = torch.randint(0, syn_gpu["ego"].shape[0], (min(64, syn_gpu["ego"].shape[0]),), device=device)
                            s_log, _, _ = train_model(
                                syn_gpu["ego"][s_idx], syn_gpu["mice"][s_idx].float(), syn_gpu["mouse_mask"][s_idx],
                                syn_gpu["enemies"][s_idx].float(), syn_gpu["enemy_mask"][s_idx],
                                syn_gpu["loot"][s_idx].float(), syn_gpu["loot_mask"][s_idx], syn_gpu["action_mask"][s_idx],
                            )
                            ce_syn = F.cross_entropy(
                                s_log.float().reshape(-1, s_log.shape[-1]),
                                syn_gpu["target_macros"][s_idx].reshape(-1),
                                ignore_index=-100,
                            )
                            aux_loss = aux_loss + 0.05 * ce_syn

                    aux_opt.zero_grad(set_to_none=True)
                    aux_loss.backward()
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 0.5)
                    aux_opt.step()
                    aux_done += 1
                    aux_kl_sum += float(kl_clone.item())
                else:
                    try:
                        pt, ei = traj_q.get(timeout=0.15)
                        _ingest_item(pt, ei)
                    except queue.Empty:
                        pass

            wait_dt = time.perf_counter() - t_wait0

            # Phase 2: Strict On-Policy PPO Policy Phase on fresh batch only
            t_gpu0 = time.perf_counter()
            upd += 1
            is_warmup = upd <= critic_warmup_updates
            kl_beta = max(min_kl_beta, init_kl_beta * (0.992 ** max(0, upd - critic_warmup_updates)))

            fresh_gpu = _pack_fresh_to_gpu(fresh_trajs, device)
            n_fresh = int(fresh_gpu["ego"].shape[0])

            train_model.train()
            tot_vloss = 0.0
            tot_kl = 0.0
            nb = 0
            kl_stopped = False

            for ep_i in range(ppo_epochs):
                if kl_stopped:
                    break
                order = torch.randperm(n_fresh, device=device)
                rot_k = (upd + ep_i) % 4
                ep_kl_sum = 0.0
                ep_nb = 0

                for s in range(0, n_fresh, batch_size):
                    idx = order[s : s + batch_size]
                    if idx.numel() < 16:
                        continue
                    ego_b, mice_b, en_b, lt_b = _gpu_rotate_batch(
                        fresh_gpu["ego"][idx], fresh_gpu["mice"][idx], fresh_gpu["enemies"][idx], fresh_gpu["loot"][idx], rot_k
                    )
                    mm_b = fresh_gpu["mouse_mask"][idx]
                    em_b = fresh_gpu["enemy_mask"][idx]
                    lm_b = fresh_gpu["loot_mask"][idx]
                    am_b = fresh_gpu["action_mask"][idx]
                    rl_b = fresh_gpu["recall_legal"][idx]
                    mac_b = fresh_gpu["macros"][idx]
                    old_lp_b = fresh_gpu["logp"][idx]
                    ract_b = fresh_gpu["rec_act"][idx]
                    old_rlp_b = fresh_gpu["rec_lp"][idx]
                    ret_b = fresh_gpu["ret"][idx]
                    adv_b = fresh_gpu["adv"][idx]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, r_log, v_pred = train_model(
                            ego_b, mice_b.float(), mm_b, en_b.float(), em_b, lt_b.float(), lm_b, am_b
                        )
                        val_loss = F.smooth_l1_loss(v_pred.float(), ret_b, beta=2.0)

                        if is_warmup:
                            loss = val_loss
                            approx_kl = torch.zeros((), device=device)
                        else:
                            lp = F.log_softmax(logits.float(), dim=-1)
                            probs = lp.exp()
                            new_lp = lp.gather(-1, mac_b.unsqueeze(-1)).squeeze(-1)
                            mm_f = mm_b.float()
                            m_cnt = mm_f.sum(-1).clamp(min=1.0)
                            log_ratio = ((new_lp - old_lp_b) * mm_f).sum(-1) / m_cnt.sqrt()

                            if rl_b.any():
                                adjusted = r_log.float() + fresh_gpu["recall_offset"][idx]
                                new_rlp = torch.distributions.Bernoulli(logits=adjusted).log_prob(ract_b)
                                log_ratio = log_ratio + torch.where(rl_b, (new_rlp - old_rlp_b) * 0.35, 0.0)

                            ratio = torch.exp(log_ratio.clamp(-4.0, 4.0))
                            approx_kl = ((ratio - 1.0) - log_ratio).mean()
                            pol_loss = -torch.min(
                                ratio * adv_b,
                                torch.clamp(ratio, 0.85, 1.15) * adv_b,
                            ).mean()
                            ent = (-(probs * lp).sum(-1) * mm_f).sum(-1).mean() / m_cnt.mean()

                            with torch.no_grad():
                                ref_logits, _, _ = bc_ref_c(
                                    ego_b, mice_b.float(), mm_b, en_b.float(), em_b, lt_b.float(), lm_b, am_b
                                )
                                ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
                            kl_bc = ((probs * (lp - ref_lp)).sum(-1) * mm_f).sum(-1).mean() / m_cnt.mean()
                            loss = pol_loss + 0.5 * val_loss - 0.008 * ent + kl_beta * kl_bc

                            if syn_gpu is not None:
                                s_idx = torch.randint(0, syn_gpu["ego"].shape[0], (min(128, syn_gpu["ego"].shape[0]),), device=device)
                                s_log, _, _ = train_model(
                                    syn_gpu["ego"][s_idx], syn_gpu["mice"][s_idx].float(), syn_gpu["mouse_mask"][s_idx],
                                    syn_gpu["enemies"][s_idx].float(), syn_gpu["enemy_mask"][s_idx],
                                    syn_gpu["loot"][s_idx].float(), syn_gpu["loot_mask"][s_idx], syn_gpu["action_mask"][s_idx],
                                )
                                ce_syn = F.cross_entropy(
                                    s_log.float().reshape(-1, s_log.shape[-1]),
                                    syn_gpu["target_macros"][s_idx].reshape(-1),
                                    ignore_index=-100,
                                )
                                loss = loss + 0.05 * ce_syn

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 0.5)
                    opt.step()

                    tot_vloss += float(val_loss.item())
                    kv = float(approx_kl.item())
                    tot_kl += kv
                    ep_kl_sum += kv
                    nb += 1
                    ep_nb += 1

                if not is_warmup and ep_nb > 0 and (ep_kl_sum / ep_nb) > target_kl:
                    kl_stopped = True

            del fresh_gpu
            ppg_anchor.load_state_dict(base_model.state_dict())
            with model_lock:
                actor_model.load_state_dict(base_model.state_dict())
            for tr in fresh_trajs:
                total_pushed += ring.push_traj(tr)
            fresh_trajs.clear()
            fresh_frames = 0

            gpu_dt = time.perf_counter() - t_gpu0
            mean_sc = float(np.mean(ep_scores)) if ep_scores else 0.0
            copy_sc = float(np.mean(ep_copies)) if ep_copies else 0.0
            win_r = float(np.mean(ep_wins)) * 100.0 if ep_wins else 0.0
            avg_k = float(np.mean(ep_kills)) if ep_kills else 0.0
            avg_l = float(np.mean(ep_losses)) if ep_losses else 0.0

            if not is_warmup and len(ep_scores) >= 16:
                sched.step(mean_sc)
            cur_lr = opt.param_groups[0]["lr"]

            if not is_warmup and len(ep_scores) >= 12 and mean_sc > best_score:
                best_score = mean_sc
                with model_lock:
                    best_model.load_state_dict(base_model.state_dict())
                _atomic_save({**kw, "model": base_model.state_dict(), "mean_score": mean_sc, "update": upd}, best_path)

            finished = update_limit is not None and upd - saved_update >= update_limit
            if upd % 5 == 0 or is_warmup or upd == saved_update + 1 or finished:
                payload = {**kw, "model": base_model.state_dict(), "mean_score": mean_sc, "update": upd}
                _atomic_save({**payload, "run_name": run_name, "optimizer": opt.state_dict(),
                              "aux_optimizer": aux_opt.state_dict(), "scheduler": sched.state_dict(),
                              "pfsp": dict(pfsp_wr)}, resume_path)
                _atomic_save(payload, latest_path)

            ppo_hist.append({"upd": upd, "mean_score": round(mean_sc, 1), "self_copy": round(copy_sc, 1), "winrate": round(win_r, 1), "lr": cur_lr})
            tag = "WARMUP" if is_warmup else "PPG-PPO"
            avg_ppo_kl = tot_kl / max(1, nb)
            avg_aux_kl = aux_kl_sum / max(1, aux_done)
            msg = (
                f"[{tag} u{upd:04d}] lr={cur_lr:.1e} sc={mean_sc:6.1f} (copy={copy_sc:6.1f} best={best_score:6.1f}) "
                f"win={win_r:4.0f}% K={avg_k:.1f} L={avg_l:.1f} vloss={tot_vloss/max(1,nb):.3f} "
                f"ppo_kl={avg_ppo_kl:.4f} aux_kl={avg_aux_kl:.4f} kl_bc={kl_beta:.3f} "
                f"fresh={n_fresh} aux={aux_done} ring={ring.size} (wait={wait_dt:.2f}s gpu={gpu_dt:.2f}s)"
            )
            print(msg, flush=True)
            _update_vis_rl(ppo_hist, [msg], run_name=run_name)
            if finished:
                break
    finally:
        stop_flag.set()
        inf_thread.join()
        for p in procs:
            p.terminate()
        for p in procs:
            p.join()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-ckpt", type=str, default=str(CKPT_DIR / "giga_bc_v3.pt"))
    ap.add_argument("--best-ckpt", type=str, default=str(CKPT_DIR / "giga_rl_v3_best.pt"))
    ap.add_argument("--latest-ckpt", type=str, default=str(CKPT_DIR / "giga_rl_v3_latest.pt"))
    ap.add_argument("--run-name", type=str, default="exp_050_giga_rl_v3")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run_async_rl(
        bc_ckpt=pathlib.Path(args.bc_ckpt),
        best_ckpt=pathlib.Path(args.best_ckpt),
        latest_ckpt=pathlib.Path(args.latest_ckpt),
        run_name=args.run_name,
        num_workers=args.workers,
    )
