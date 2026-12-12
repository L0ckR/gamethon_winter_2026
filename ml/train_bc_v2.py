"""BC v2 Trainer: 5.26M Entity+Ego-Grid Transformer (d=256, L=6) with 4x Rotational Augmentation,
Class-B + Top-Champion Teachers on Calibrated Maps, BF16 Triton Compile, and ReduceLROnPlateau until Plateau!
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
from sim.constants import NAME_TO_DIR, dash_target_reach
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

STATE_DIR = ROOT / "vis" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = ROOT / "ml" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def _write_ml_metrics(stage: str, bc_hist: list, logs: list, output_dir=None) -> None:
    p = output_dir / "bc_metrics.json" if output_dir else STATE_DIR / "ml_metrics.json"
    prev = {}
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    tmp = p.with_suffix(".bc.tmp")
    tmp.write_text(json.dumps({
        "stage": stage,
        "run": output_dir.name if output_dir else "BC v2",
        "bc_history": bc_hist[-300:],
        "ppo_history": (prev.get("ppo_history") or [])[-300:],
        "logs": logs[-80:],
        "updated_at": datetime.datetime.now().isoformat(),
    }, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def _rotate_sample_90(sample: dict, k: int) -> dict:
    """Exact 90-deg clockwise (k=1,2,3) symmetry augmentation for ego-grid, relative (dx,dy), facing & TURN actions!"""
    if k == 0:
        return sample
    f = sample["feats"]
    # Rotate ego grid [C, H, W] clockwise k times (axes (1,2), k=-k in np.rot90 since rot90 is CCW)
    ego = np.rot90(f["ego"], k=-k, axes=(1, 2)).copy()

    def _rot_xy(dx, dy):
        # Screen coords: x right, y down. 90 deg CW: (dx, dy) -> (-dy, dx)
        for _ in range(k):
            dx, dy = -dy, dx
        return dx, dy

    allies = f["allies"].copy()
    dx, dy = _rot_xy(allies[:, 0].copy(), allies[:, 1].copy())
    allies[:, 0], allies[:, 1] = dx, dy
    allies[:, 3:7] = np.roll(allies[:, 3:7], shift=k, axis=1)

    enemies = f["enemies"].copy()
    dx, dy = _rot_xy(enemies[:, 0].copy(), enemies[:, 1].copy())
    enemies[:, 0], enemies[:, 1] = dx, dy
    enemies[:, 3:7] = np.roll(enemies[:, 3:7], shift=k, axis=1)

    cands = f["cands"].copy()
    dx, dy = _rot_xy(cands[:, 0].copy(), cands[:, 1].copy())
    cands[:, 0], cands[:, 1] = dx, dy

    act = sample["action"]
    act_mask = f["action_mask"].copy()
    turn_base = MAX_CANDS + MAX_ENEMIES
    act_mask[turn_base:turn_base + 4] = np.roll(act_mask[turn_base:turn_base + 4], shift=k)
    if turn_base <= act < turn_base + 4:
        act = turn_base + ((act - turn_base + k) % 4)

    return {
        "feats": {
            "ego": ego,
            "global": f["global"],
            "allies": allies,
            "ally_mask": f["ally_mask"],
            "enemies": enemies,
            "enemy_mask": f["enemy_mask"],
            "cands": cands,
            "cand_mask": f["cand_mask"],
            "action_mask": act_mask,
        },
        "action": act,
        "recall": sample["recall"],
        "value_target": sample["value_target"],
    }


def _collect_episode_v2(args: Tuple[int, List[str], int, str]) -> List[dict]:
    seed, archetypes, max_turns, scale, *extra = args
    replay_path = extra[0] if extra else None
    combat = len(extra) > 1 and extra[1]
    solo = "solo_beam" in archetypes
    from ml.solo_history import SoloHistory
    history = SoloHistory()
    rng = random.Random(seed)
    cfg = random_maze_config(rng, scale=scale)
    cfg.max_turns = max_turns
    if combat:
        cfg.num_spawns = max(cfg.num_spawns, len(archetypes) + 3)

    team_ids = [f"t{i}_{a}" for i, a in enumerate(archetypes)]
    agents: Dict[str, WaveSyncBeamAgent] = {tid: create_agent(a) for tid, a in zip(team_ids, archetypes)}
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"bc2-{seed}")

    if scale == "server" or combat:
        active = sum(any(m.alive for m in team.mice) for team in eng.teams.values())
        print(f"seed={seed} grid={eng.maze.width}x{eng.maze.height} active_teams={active}/{len(agents)}", flush=True)
        if active != len(agents):
            raise RuntimeError(f"Only {active} teams spawned in seed {seed}")
    frames = []
    def save_replay():
        target = pathlib.Path(replay_path)
        tmp = target.with_suffix(".tmp")
        with tmp.open("w") as stream:
            json.dump({"exp_id":target.parent.name,"seed":seed,"focus_team":team_ids[0],
                       "map":eng.get_static_map_for_vis(),"frames":frames},stream,separators=(",",":"))
        tmp.replace(target)

    if combat:
        from experiments.bc_live_league import participant_rows
        target = pathlib.Path(replay_path).with_name(f"participants_{seed}.json")
        labels = dict(zip(team_ids, archetypes))

        def save_participants():
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "test": f"Сбор BC · seed {seed}", "turn": eng.turn_no,
                "participants": participant_rows(eng, labels, team_ids[0], focus_role="Учитель"),
                "finished": eng.finished,
            }))
            tmp.replace(target)

        save_participants()

    ep_records: Dict[str, List[dict]] = {tid: [] for tid in team_ids}

    for turn in range(max_turns):
        if replay_path and turn % 8 == 0:
            frames.append(eng.get_full_frame_for_vis(team_ids[0]))
            if turn == 16:
                save_replay()
        cmds = {}
        attack_examples = []
        for tid in team_ids:
            obs = eng.get_observation(tid)
            if combat:
                obs = {k: v for k, v in obs.items() if k != "_simMeta"}
            ag = agents[tid]
            cmd = ag.act(obs)
            cmds[tid] = cmd

            if (combat or eng.turn_no % 2 == 0) and obs.get("mice") and (not solo or ag.name == "solo_beam"):
                mice = obs["mice"]
                mem = ag.mem
                frontiers = mem.get_frontiers(max_count=26)
                enemy_list = list(mem.enemies.values())[:MAX_ENEMIES]
                enemy_id_to_idx = {str(e["id"]): j for j, e in enumerate(enemy_list)}
                cmd_by_id = {c["id"]: c for c in (cmd.get("mice") or [])}
                did_recall = 1.0 if cmd.get("recall") else 0.0
                targets_dbg = (ag.last_debug or {}).get("targets") or {}

                for m in mice:
                    mid = m["id"]
                    helper = ag.brains[mid] if solo else ag
                    if solo:
                        mem = helper.mem
                        frontiers = mem.get_frontiers(max_count=30)
                        enemy_list = list(mem.enemies.values())[:MAX_ENEMIES]
                        enemy_id_to_idx = {str(e["id"]): j for j,e in enumerate(enemy_list)}
                    cands = helper._gather_candidates_for_mouse(m, set(), frontiers)[:MAX_CANDS]
                    can_dash = [
                        int(m.get("dashCooldown", 0)) == 0
                        and int(e.get("immunityTurns", 0)) == 0
                        and mid in (e.get("seenBy") or [])
                        and abs(int(e["position"][0]) - int(m["position"][0]))
                        + abs(int(e["position"][1]) - int(m["position"][1])) <= dash_target_reach(m)
                        for e in enemy_list
                    ]
                    feats = extract_entity_features(mem, m, [m] if solo else mice, cands, enemy_list, can_dash)

                    if solo:
                        history.encode(feats, mem, m)
                    mc = cmd_by_id.get(mid) or {}
                    act_idx = NUM_ACTIONS - 1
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
                    elif mc.get("path") and mid in targets_dbg and cands:
                        tx, ty = targets_dbg[mid]["target"]
                        act_idx = min(range(len(cands)), key=lambda k: abs(cands[k].x - tx) + abs(cands[k].y - ty))

                    if mc and act_idx == NUM_ACTIONS - 1:
                        continue
                    if feats["action_mask"][act_idx]:
                        sample = {
                            "feats": feats,
                            "action": act_idx,
                            "recall": did_recall,
                            "score_now": float(eng.teams[tid].score if combat else mem.est_score),
                        }
                        if not combat or eng.turn_no % 2 == 0:
                            ep_records[tid].append(sample)
                        if combat and MAX_CANDS <= act_idx < MAX_CANDS + MAX_ENEMIES:
                            attack_examples.append((tid, mid, sample))
            if solo and ag.name == "solo_beam":
                history.advance(obs, cmd)
        done = eng.step(cmds)
        for tid, mid, sample in attack_examples:
            team = eng.teams[tid]
            if mid in team.step_kill_attackers and any(m.id == mid and m.alive for m in team.mice):
                sample["winning_attack"] = True
                if turn % 2:
                    ep_records[tid].append(sample)
        if combat and (done or eng.turn_no % 20 == 0):
            save_participants()
        if done:
            break

    if replay_path:
        frames.append(eng.get_full_frame_for_vis(team_ids[0]))
        save_replay()

    # Keep top-2 winning teams per calibrated game (heavily dominated by Class-B & top killers!)
    standings = eng.get_standings()
    top_tids = {r["team_id"]: float(r["score"]) for r in standings[:2]}
    if solo:
        top_tids = {r["team_id"]:float(r["score"]) for r in standings if agents[r["team_id"]].name == "solo_beam"}
    out = []
    for tid, final_sc in top_tids.items():
        for rec in ep_records[tid]:
            rec["value_target"] = (final_sc - rec["score_now"]) / 1000.0
            out.append(rec)
    return out


def train_bc_v2(
    num_episodes: int = 60,
    batch_size: int = 512,
    workers: int = 12,
    d_model: int = 256,
    nhead: int = 8,
    num_layers: int = 6,
    lr: float = 4e-4,
    lr_patience: int = 4,
    lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    early_stop_patience: int = 12,
    max_epochs: int = 1000,
    solo: bool = False,
    seed_start: int = 5000,
    scale: str | None = None,
    team_count: int | None = None,
    output_dir: pathlib.Path | None = None,
    combat: bool = False,
    warm_start: pathlib.Path | None = None,
) -> pathlib.Path:
    logs = [f"[{datetime.datetime.now().strftime('%H:%M:%S')}] BC v2: Collecting {num_episodes} calibrated games (Class-B + Top Archetypes) on {workers} cores..."]
    bc_hist: List[dict] = []
    _write_ml_metrics("bc_v2_collecting", bc_hist, logs, output_dir)

    pool_others = ["assassin_pack", "center_camper_ganker", "wave_sync_beam", "tank_survivor", "greedy_farmer", "ring_sweeper"]
    if combat:
        from experiments.bc_live_league import COMBAT_OPPONENTS
        pool_others = list(COMBAT_OPPONENTS)
    rng = random.Random(2026)
    jobs = []
    for i in range(num_episodes):
        size = team_count if team_count is not None else (25 if solo else 6)
        if size < 2:
            raise ValueError("A training lobby needs at least two teams")
        lobby = ["solo_beam"] if solo else ["centralized_squad"] * 2
        if combat:
            lobby += ["assassin_pack", "center_camper_ganker", "hydra_pack_breakthrough"] * 4
        while len(lobby) < size:
            lobby.extend(rng.sample(pool_others, k=min(len(pool_others), size-len(lobby))))
        replay = output_dir / f"replay_seed_{seed_start+i}.json" if output_dir else None
        jobs.append((seed_start+i, lobby, 260, scale or ("server" if solo else "small"), replay, combat))

    train_raw, val_samples = [], []
    holdout = set(rng.sample(range(num_episodes),max(1,num_episodes//8)))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_collect_episode_v2, j):i for i,j in enumerate(jobs)}
        done_n = 0
        for f in as_completed(futs):
            (val_samples if futs[f] in holdout else train_raw).extend(f.result())
            done_n += 1
            if combat or done_n % 6 == 0 or done_n == num_episodes:
                logs.append(f"BC v2 collected {done_n}/{num_episodes} games -> {len(train_raw)+len(val_samples)} raw samples ({time.perf_counter()-t0:.1f}s)")
                _write_ml_metrics("bc_v2_collecting", bc_hist, logs, output_dir)
                print(logs[-1], flush=True)

    if combat:
        winners = [sample for sample in train_raw if sample.get("winning_attack")]
        logs.append(f"BC · атаки с убийством и выживанием: {len(winners)} в обучении, "
                    f"{sum(bool(s.get('winning_attack')) for s in val_samples)} в валидации")
        print(logs[-1], flush=True)
        if not winners or not val_samples:
            _write_ml_metrics("bc_failed", bc_hist, logs, output_dir)
            raise RuntimeError("Insufficient combat demonstrations")
        train_raw.extend(winners * 3)

    # Apply 4x rotational symmetry augmentation (0, 90, 180, 270 deg) to training set!
    train_aug = []
    for s in train_raw:
        for k in range(4):
            train_aug.append(_rotate_sample_90(s, k))
    random.shuffle(train_aug)

    def _pack(slist: List[dict]):
        return (
            np.stack([s["feats"]["ego"] for s in slist]),
            np.stack([s["feats"]["global"] for s in slist]),
            np.stack([s["feats"]["allies"] for s in slist]),
            np.stack([s["feats"]["ally_mask"] for s in slist]),
            np.stack([s["feats"]["enemies"] for s in slist]),
            np.stack([s["feats"]["enemy_mask"] for s in slist]),
            np.stack([s["feats"]["cands"] for s in slist]),
            np.stack([s["feats"]["cand_mask"] for s in slist]),
            np.stack([s["feats"]["action_mask"] for s in slist]),
            np.array([s["action"] for s in slist], dtype=np.int64),
            np.array([s["recall"] for s in slist], dtype=np.float32),
            np.array([s["value_target"] for s in slist], dtype=np.float32),
        )

    tr_pack = _pack(train_aug)
    va_pack = _pack(val_samples)
    N_tr = len(train_aug)
    N_va = len(val_samples)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    import os, shutil
    zig_cc = str(ROOT / ".venv" / "bin" / "cc")
    if pathlib.Path(zig_cc).exists():
        os.environ.setdefault("CC", zig_cc)
    cc_bin = os.environ.get("CC") or shutil.which("cc")
    base_model = DatsTransformerPolicy(d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=0.15).to(device)
    if solo:
        base_model.load_state_dict(torch.load(warm_start or CKPT_DIR / "bc_v2_256.pt",map_location=device,weights_only=True)["model"])
    model = torch.compile(base_model) if (device.type == "cuda" and cc_bin) else base_model

    opt = MatrixMuon(base_model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr
    )

    # Pin entire training + validation dataset in fast CUDA/pinned tensors for 95%+ RTX 4080 utilization!
    tr_gpu = tuple(torch.from_numpy(a).to(device) for a in tr_pack)
    va_gpu = tuple(torch.from_numpy(a).to(device) for a in va_pack)

    logs.append(
        f"BC v2 Training {sum(p.numel() for p in base_model.parameters())/1e6:.2f}M Transformer (d={d_model}, L={num_layers}) "
        f"with 4x aug: N_train={N_tr}, N_val={N_va} pinned on {device} (BF16 + TF32 + SDPA) until plateau!"
    )
    _write_ml_metrics("bc_v2_training", bc_hist, logs, output_dir)
    print(logs[-1], flush=True)

    ckpt_path = output_dir / "best.pt" if output_dir else CKPT_DIR / ("bc_solo_history.pt" if solo else "bc_v2_256.pt")
    best_val_loss = float("inf")
    best_val_acc = 0.0
    no_improve = 0

    for ep in range(1, max_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(N_tr, device=device)
        tr_loss = 0.0
        nb = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s:s + batch_size]
            ego_b = tr_gpu[0][idx]
            glob_b = tr_gpu[1][idx]
            all_b = tr_gpu[2][idx]
            allm_b = tr_gpu[3][idx]
            en_b = tr_gpu[4][idx]
            enm_b = tr_gpu[5][idx]
            cn_b = tr_gpu[6][idx]
            cnm_b = tr_gpu[7][idx]
            am_b = tr_gpu[8][idx]
            ya_b = tr_gpu[9][idx]
            yr_b = tr_gpu[10][idx]
            yv_b = tr_gpu[11][idx]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, r_log, v_pred = model(ego_b, glob_b, all_b, allm_b, en_b, enm_b, cn_b, cnm_b, am_b)
                # IMPORTANT: label_smoothing must be 0.0 with hard -1e9 action masking!
                loss_act = F.cross_entropy(logits.float(), ya_b)
                loss_rec = F.binary_cross_entropy_with_logits(r_log.float(), yr_b)
                loss_val = F.mse_loss(v_pred.float(), yv_b)
                loss = loss_act + 0.2 * loss_rec + 0.3 * loss_val

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            nb += 1

        # Batched Validation on GPU
        model.eval()
        v_loss_sum = 0.0
        v_corr = 0
        with torch.no_grad():
            for s in range(0, N_va, batch_size):
                sl = slice(s, min(N_va, s + batch_size))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl, _, _ = model(
                        va_gpu[0][sl], va_gpu[1][sl], va_gpu[2][sl], va_gpu[3][sl],
                        va_gpu[4][sl], va_gpu[5][sl], va_gpu[6][sl], va_gpu[7][sl], va_gpu[8][sl]
                    )
                ya_v = va_gpu[9][sl]
                v_loss_sum += float(F.cross_entropy(vl.float(), ya_v, reduction="sum").item())
                v_corr += int((vl.argmax(dim=-1) == ya_v).sum().item())

        val_loss = v_loss_sum / max(1, N_va)
        val_acc = v_corr / max(1, N_va)
        tr_loss /= max(1, nb)

        sched.step(val_loss)
        cur_lr = opt.param_groups[0]["lr"]

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = max(best_val_acc, val_acc)
            no_improve = 0
            tmp_checkpoint = ckpt_path.with_suffix(".tmp")
            torch.save({
                "model": base_model.state_dict(),
                "d_model": d_model,
                "nhead": nhead,
                "num_layers": num_layers,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch": ep,
            }, tmp_checkpoint)
            tmp_checkpoint.replace(ckpt_path)
        else:
            no_improve += 1

        bc_hist.append({"epoch": ep, "loss": round(tr_loss, 4), "val_loss": round(val_loss, 4), "acc": round(val_acc, 4), "lr": cur_lr})
        msg = f"[BC-v2 ep {ep:03d}] lr={cur_lr:.1e} tr={tr_loss:.4f} val={val_loss:.4f} acc={val_acc*100:.1f}% (best={best_val_acc*100:.1f}%, no_imp={no_improve}/{early_stop_patience}) {time.perf_counter()-t_ep:.1f}s"
        logs.append(msg)
        print(msg, flush=True)
        _write_ml_metrics("bc_v2_training", bc_hist, logs, output_dir)

        if no_improve >= early_stop_patience:
            logs.append(f"[BC-v2 PLATEAU] Converged ep {ep} | best val_loss={best_val_loss:.4f}, best acc={best_val_acc*100:.1f}%")
            _write_ml_metrics("bc_v2_ready", bc_hist, logs, output_dir)
            break

    _write_ml_metrics("bc_v2_ready", bc_hist, logs, output_dir)
    return ckpt_path


if __name__ == "__main__":
    train_bc_v2()
