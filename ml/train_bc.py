"""Behavior Cloning (BC) dataset generator & CUDA Transformer trainer (RTX 4080).

Collects diverse expert trajectories from the sandbox league (all 8 archetypes + top beam configs),
trains DatsTransformerPolicy with Action-Masked Cross-Entropy + Recall BCE + Value MSE,
and streams live training curves & logs to vis/state/ml_metrics.json!
"""
from __future__ import annotations
import datetime
import json
import pathlib
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.muon import MatrixMuon
from agents.archetypes import ARCHETYPE_CONFIGS, create_agent
from agents.beam_agent import WaveSyncBeamAgent
from ml.features import (
    MAX_CANDS,
    MAX_ENEMIES,
    NUM_ACTIONS,
    extract_entity_features,
)
from ml.model import DatsTransformerPolicy
from sim.constants import DIR_NAMES, NAME_TO_DIR, dash_target_reach
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

STATE_DIR = ROOT / "vis" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = ROOT / "ml" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def _write_ml_metrics(stage: str, bc_hist: list, ppo_hist: list, logs: list) -> None:
    p = STATE_DIR / "ml_metrics.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "stage": stage,
        "bc_history": bc_hist[-200:],
        "ppo_history": ppo_hist[-200:],
        "logs": logs[-80:],
        "updated_at": datetime.datetime.now().isoformat(),
    }, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def _collect_episode_samples(args: Tuple[int, List[str], int, str]) -> List[dict]:
    """Run one sandbox episode with diverse archetypes and record (features, expert_action, return)."""
    seed, archetypes, max_turns, scale = args
    rng = random.Random(seed)
    cfg = random_maze_config(rng, scale=scale)
    cfg.max_turns = max_turns

    team_ids = [f"t{i}_{a}" for i, a in enumerate(archetypes)]
    agents: Dict[str, WaveSyncBeamAgent] = {tid: create_agent(a) for tid, a in zip(team_ids, archetypes)}
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"bc-{seed}")

    # Record trajectories for top-performing / diverse archetypes
    ep_records: Dict[str, List[dict]] = {tid: [] for tid in team_ids}

    for _ in range(max_turns):
        cmds = {}
        for tid in team_ids:
            obs = eng.get_observation(tid)
            ag = agents[tid]
            cmd = ag.act(obs)
            cmds[tid] = cmd

            # Sample every 3rd turn to keep dataset diverse and non-redundant
            if eng.turn_no % 3 == 0 and obs.get("mice"):
                mice = obs["mice"]
                mem = ag.mem
                frontiers = mem.get_frontiers(max_count=30)
                enemy_list = list(mem.enemies.values())[:MAX_ENEMIES]
                enemy_id_to_idx = {str(e["id"]): j for j, e in enumerate(enemy_list)}
                cmd_by_id = {c["id"]: c for c in (cmd.get("mice") or [])}
                did_recall = 1.0 if cmd.get("recall") else 0.0
                targets_dbg = (ag.last_debug or {}).get("targets") or {}

                for m in mice:
                    mid = m["id"]
                    cands = ag._gather_candidates_for_mouse(m, set(), frontiers)[:MAX_CANDS]
                    # Determine which enemies this mouse can dash
                    can_dash = []
                    for e in enemy_list:
                        eid = str(e["id"])
                        ok = (
                            int(m.get("dashCooldown", 0)) == 0
                            and int(e.get("immunityTurns", 0)) == 0
                            and mid in (e.get("seenBy") or [])
                            and abs(int(e["position"][0]) - int(m["position"][0]))
                            + abs(int(e["position"][1]) - int(m["position"][1])) <= dash_target_reach(m)
                        )
                        can_dash.append(ok)

                    feats = extract_entity_features(mem, m, mice, cands, enemy_list, can_dash)

                    # Map expert command -> discrete macro-action index in [0..42]
                    mc = cmd_by_id.get(mid) or {}
                    act_idx = NUM_ACTIONS - 1  # default wait
                    if mc.get("target") and str(mc["target"]) in enemy_id_to_idx:
                        j = enemy_id_to_idx[str(mc["target"])]
                        if feats["action_mask"][MAX_CANDS + j]:
                            act_idx = MAX_CANDS + j
                    elif mc.get("heal"):
                        h_amt = min(2, max(1, int(mc["heal"])))
                        cand_a = MAX_CANDS + MAX_ENEMIES + 4 + (h_amt - 1)
                        if feats["action_mask"][cand_a]:
                            act_idx = cand_a
                    elif mc.get("facing") and not mc.get("path"):
                        fd = NAME_TO_DIR.get(mc["facing"], 0)
                        act_idx = MAX_CANDS + MAX_ENEMIES + fd
                    elif mid in targets_dbg and cands:
                        tx, ty = targets_dbg[mid]["target"]
                        best_k = min(range(len(cands)), key=lambda k: abs(cands[k].x - tx) + abs(cands[k].y - ty))
                        act_idx = best_k

                    if feats["action_mask"][act_idx]:
                        ep_records[tid].append({
                            "feats": feats,
                            "action": act_idx,
                            "recall": did_recall,
                            "score_now": float(mem.est_score),
                        })

        if eng.step(cmds):
            break

    # Attach final team score as value target (only keep top 3 teams per match so BC learns winners!)
    standings = eng.get_standings()
    top_tids = {r["team_id"]: float(r["score"]) for r in standings[:3]}
    out = []
    for tid, final_sc in top_tids.items():
        for rec in ep_records[tid]:
            rec["value_target"] = (final_sc - rec["score_now"]) / 1000.0
            out.append(rec)
    return out


def train_bc(
    num_episodes: int = 24,
    max_epochs: int = 1000,
    batch_size: int = 256,
    workers: int = 10,
    lr: float = 3e-4,
    lr_patience: int = 4,
    lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    early_stop_patience: int = 14,
) -> pathlib.Path:
    logs = [f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Starting BC dataset collection ({num_episodes} sandbox games on {workers} cores)..."]
    bc_hist: List[dict] = []
    _write_ml_metrics("bc_collecting", bc_hist, [], logs)

    all_archs = list(ARCHETYPE_CONFIGS.keys())
    jobs = []
    rng = random.Random(42)
    for i in range(num_episodes):
        # Mix diverse 6-team lobbies including top performers
        lobby = ["assassin_pack", "center_camper_ganker", "adaptive_hybrid", "wave_sync_beam"]
        lobby += rng.sample([a for a in all_archs if a not in lobby], k=2)
        jobs.append((1000 + i, lobby, 260, "small"))

    samples: List[dict] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_collect_episode_samples, j) for j in jobs]
        done_n = 0
        for f in as_completed(futs):
            ep_s = f.result()
            samples.extend(ep_s)
            done_n += 1
            if done_n % 4 == 0 or done_n == num_episodes:
                logs.append(f"Collected {done_n}/{num_episodes} episodes -> {len(samples)} expert samples ({time.perf_counter()-t0:.1f}s)")
                _write_ml_metrics("bc_collecting", bc_hist, [], logs)

    # Stack tensors on CPU then stream mini-batches to RTX 4080
    random.shuffle(samples)
    N = len(samples)
    ego = np.stack([s["feats"]["ego"] for s in samples])
    glob = np.stack([s["feats"]["global"] for s in samples])
    allies = np.stack([s["feats"]["allies"] for s in samples])
    ally_m = np.stack([s["feats"]["ally_mask"] for s in samples])
    enemies = np.stack([s["feats"]["enemies"] for s in samples])
    enemy_m = np.stack([s["feats"]["enemy_mask"] for s in samples])
    cands = np.stack([s["feats"]["cands"] for s in samples])
    cand_m = np.stack([s["feats"]["cand_mask"] for s in samples])
    act_m = np.stack([s["feats"]["action_mask"] for s in samples])
    acts = np.array([s["action"] for s in samples], dtype=np.int64)
    recalls = np.array([s["recall"] for s in samples], dtype=np.float32)
    vals = np.array([s["value_target"] for s in samples], dtype=np.float32)

    split = int(N * 0.9)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DatsTransformerPolicy(d_model=192, nhead=6, num_layers=4).to(device)
    opt = MatrixMuon(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr
    )

    logs.append(f"Training DatsTransformerPolicy ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params) on {device}, N={N}, until plateau (ReduceLROnPlateau)")
    _write_ml_metrics("bc_training", bc_hist, [], logs)

    ckpt_path = CKPT_DIR / "bc_transformer_v1.pt"
    best_val_loss = float("inf")
    best_val_acc = -1.0
    no_improve = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(split)
        tr_loss = 0.0
        tr_acc = 0.0
        n_batches = 0

        for start in range(0, split, batch_size):
            idx = perm[start:start + batch_size]
            logits, r_log, v_pred = model(
                torch.from_numpy(ego[idx]).to(device),
                torch.from_numpy(glob[idx]).to(device),
                torch.from_numpy(allies[idx]).to(device),
                torch.from_numpy(ally_m[idx]).to(device),
                torch.from_numpy(enemies[idx]).to(device),
                torch.from_numpy(enemy_m[idx]).to(device),
                torch.from_numpy(cands[idx]).to(device),
                torch.from_numpy(cand_m[idx]).to(device),
                torch.from_numpy(act_m[idx]).to(device),
            )
            y_act = torch.from_numpy(acts[idx]).to(device)
            y_rec = torch.from_numpy(recalls[idx]).to(device)
            y_val = torch.from_numpy(vals[idx]).to(device)

            loss_act = F.cross_entropy(logits, y_act)
            loss_rec = F.binary_cross_entropy_with_logits(r_log, y_rec)
            loss_val = F.mse_loss(v_pred, y_val)
            loss = loss_act + 0.2 * loss_rec + 0.3 * loss_val

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_loss += float(loss.item())
            tr_acc += float((logits.argmax(dim=-1) == y_act).float().mean().item())
            n_batches += 1

        # Validation
        model.eval()
        with torch.no_grad():
            v_idx = np.arange(split, N)
            v_logits, _, v_pred = model(
                torch.from_numpy(ego[v_idx]).to(device),
                torch.from_numpy(glob[v_idx]).to(device),
                torch.from_numpy(allies[v_idx]).to(device),
                torch.from_numpy(ally_m[v_idx]).to(device),
                torch.from_numpy(enemies[v_idx]).to(device),
                torch.from_numpy(enemy_m[v_idx]).to(device),
                torch.from_numpy(cands[v_idx]).to(device),
                torch.from_numpy(cand_m[v_idx]).to(device),
                torch.from_numpy(act_m[v_idx]).to(device),
            )
            y_va = torch.from_numpy(acts[v_idx]).to(device)
            val_loss = float(F.cross_entropy(v_logits, y_va).item())
            val_acc = float((v_logits.argmax(dim=-1) == y_va).float().mean().item())

        sched.step(val_loss)
        cur_lr = opt.param_groups[0]["lr"]

        tr_loss /= max(1, n_batches)
        tr_acc /= max(1, n_batches)
        bc_hist.append({"epoch": ep, "loss": round(tr_loss, 4), "val_loss": round(val_loss, 4), "acc": round(val_acc, 4), "lr": cur_lr})
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = max(best_val_acc, val_acc)
            no_improve = 0
            torch.save({"model": model.state_dict(), "val_acc": val_acc, "val_loss": val_loss, "epoch": ep}, ckpt_path)
        else:
            no_improve += 1

        logs.append(f"[BC ep {ep:03d}] lr={cur_lr:.1e} tr={tr_loss:.4f} val={val_loss:.4f} acc={val_acc*100:.1f}% (no_imp={no_improve}/{early_stop_patience})")
        _write_ml_metrics("bc_training", bc_hist, [], logs)
        print(logs[-1], flush=True)

        if no_improve >= early_stop_patience and cur_lr <= min_lr * 2.1:
            logs.append(f"[BC PLATEAU] Converged at epoch {ep} (best val_loss={best_val_loss:.4f}, best acc={best_val_acc*100:.1f}%)")
            break

    _write_ml_metrics("bc_ready", bc_hist, [], logs)
    return ckpt_path


if __name__ == "__main__":
    train_bc()
