"""Train 16.53M GigaSquadTransformer via Behavioral Cloning v3 (100% VRAM + On-GPU 4x Symmetry + BF16 + ReduceLROnPlateau)."""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys
import time
from typing import Dict

import torch
import torch.nn.functional as F

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.muon import MatrixMuon
from ml.v3.model import GigaSquadTransformer

DATA_PATH = ROOT / "ml" / "v3" / "data" / "bc_v3_dataset.pt"
CKPT_DIR = ROOT / "ml" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR = ROOT / "vis" / "state"


def _gpu_rotate_batch(
    ego: torch.Tensor,      # [B, M, 14, 21, 21] uint8
    mice: torch.Tensor,     # [B, M, 40] float16
    enemies: torch.Tensor,  # [B, M, 6, 18] float16
    loot: torch.Tensor,     # [B, M, 8, 16] float16
    k: int,
):
    """Exact 90-deg CW symmetry rotation directly on CUDA tensors (zero CPU overhead!)."""
    k = k % 4
    if k == 0:
        return ego, mice, enemies, loot

    ego_r = torch.rot90(ego, k=-k, dims=(-2, -1))
    mice_r = mice.clone()
    enemies_r = enemies.clone()
    loot_r = loot.clone()

    def _rot_xy(x, y):
        if k == 1:
            return -y, x
        if k == 2:
            return -x, -y
        return y, -x

    ncos, nsin = _rot_xy(mice_r[..., 2], mice_r[..., 1])
    mice_r[..., 2], mice_r[..., 1] = ncos, nsin
    mice_r[..., 5:9] = torch.roll(mice_r[..., 5:9], shifts=k, dims=-1)
    for kb in range(4):
        ix, iy = 27 + kb * 3, 28 + kb * 3
        mice_r[..., ix], mice_r[..., iy] = _rot_xy(mice_r[..., ix], mice_r[..., iy])

    enemies_r[..., 0], enemies_r[..., 1] = _rot_xy(enemies_r[..., 0], enemies_r[..., 1])
    enemies_r[..., 4:8] = torch.roll(enemies_r[..., 4:8], shifts=k, dims=-1)
    enemies_r[..., 12], enemies_r[..., 13] = _rot_xy(enemies_r[..., 12], enemies_r[..., 13])

    loot_r[..., 0], loot_r[..., 1] = _rot_xy(loot_r[..., 0], loot_r[..., 1])
    return ego_r, mice_r, enemies_r, loot_r


def _update_vis_bc(bc_hist: list, logs: list, stage: str = "bc_v3_training") -> None:
    p = STATE_DIR / "ml_metrics.json"
    prev = {}
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "run": "exp_049_giga_bc_v3",
        "stage": stage,
        "bc_history": bc_hist[-200:],
        "ppo_history": (prev.get("ppo_history") or [])[-200:],
        "logs": ((prev.get("logs") or []) + logs)[-80:],
        "updated_at": datetime.datetime.now().isoformat(),
    }, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def train_bc_v3(
    data_path: pathlib.Path = DATA_PATH,
    out_ckpt: pathlib.Path | None = None,
    warm_start: pathlib.Path | None = None,
    batch_size: int = 256,
    lr: float = 3e-4,
    min_lr: float = 1e-6,
    max_epochs: int = 120,
    patience_lr: int = 4,
    early_stop: int = 14,
) -> pathlib.Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for train_bc_v3 (CPU fallback disabled)")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"Training BC v3 on {torch.cuda.get_device_name(0)}", flush=True)

    raw = torch.load(str(data_path), weights_only=True)
    N = raw["ego"].shape[0]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
    n_val = max(2000, int(N * 0.08))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Pin entire dataset in RTX 4080 VRAM (uint8 + float16 -> ultra-compact!)
    keys = ("ego", "mice", "mouse_mask", "enemies", "enemy_mask", "loot", "loot_mask", "action_mask", "recall_legal", "target_macros", "target_recall")
    tr = {k: raw[k][tr_idx].to(device) for k in keys}
    va = {k: raw[k][val_idx].to(device) for k in keys}
    del raw
    torch.cuda.empty_cache()

    n_tr = tr["ego"].shape[0]
    vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"Dataset pinned in VRAM: train={n_tr:,} val={n_val:,} | VRAM={vram_gb:.2f} GiB", flush=True)

    base_model = GigaSquadTransformer(d_model=384, nhead=8, local_layers=4, squad_layers=4, dropout=0.05).to(device)
    if warm_start is not None and warm_start.exists():
        wck = torch.load(str(warm_start), map_location=device, weights_only=True)
        base_model.load_state_dict(wck["model"])
        print(f"Warm-started from {warm_start}", flush=True)
    zig_cc = str(ROOT / ".venv" / "bin" / "cc")
    if pathlib.Path(zig_cc).exists():
        os.environ.setdefault("CC", zig_cc)
    try:
        model = torch.compile(base_model)
        compiled = True
    except Exception as exc:
        print(f"torch.compile skipped ({exc}); using native CUDA BF16", flush=True)
        model = base_model
        compiled = False

    opt = MatrixMuon(base_model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=patience_lr, min_lr=min_lr)

    ckpt_path = out_ckpt or (CKPT_DIR / "giga_bc_v3.pt")
    best_val_loss = float("inf")
    no_imp = 0
    bc_hist = []

    for ep in range(1, max_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        tr_nb = 0

        for s in range(0, n_tr, batch_size):
            idx = order[s : s + batch_size]
            rot_k = (ep + tr_nb) % 4
            ego_b, mice_b, en_b, lt_b = _gpu_rotate_batch(
                tr["ego"][idx], tr["mice"][idx], tr["enemies"][idx], tr["loot"][idx], rot_k
            )
            mm_b = tr["mouse_mask"][idx]
            em_b = tr["enemy_mask"][idx]
            lm_b = tr["loot_mask"][idx]
            am_b = tr["action_mask"][idx]
            rl_b = tr["recall_legal"][idx]
            ym_b = tr["target_macros"][idx]
            yr_b = tr["target_recall"][idx]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, rec_log, _ = model(ego_b, mice_b.float(), mm_b, en_b.float(), em_b, lt_b.float(), lm_b, am_b)
                ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ym_b.reshape(-1), ignore_index=-100)
                if rl_b.any():
                    bce = F.binary_cross_entropy_with_logits(rec_log.float()[rl_b], yr_b[rl_b])
                    loss = ce + 0.15 * bce
                else:
                    loss = ce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_nb += 1

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_corr = 0
        val_tot = 0
        val_nb = 0
        with torch.no_grad():
            for s in range(0, n_val, batch_size):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, rec_log, _ = model(
                        va["ego"][s:s+batch_size],
                        va["mice"][s:s+batch_size].float(),
                        va["mouse_mask"][s:s+batch_size],
                        va["enemies"][s:s+batch_size].float(),
                        va["enemy_mask"][s:s+batch_size],
                        va["loot"][s:s+batch_size].float(),
                        va["loot_mask"][s:s+batch_size],
                        va["action_mask"][s:s+batch_size],
                    )
                    ym_v = va["target_macros"][s:s+batch_size]
                    ce_v = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ym_v.reshape(-1), ignore_index=-100)
                    rl_v = va["recall_legal"][s:s+batch_size]
                    if rl_v.any():
                        bce_v = F.binary_cross_entropy_with_logits(rec_log.float()[rl_v], va["target_recall"][s:s+batch_size][rl_v])
                        v_loss = ce_v + 0.15 * bce_v
                    else:
                        v_loss = ce_v
                    preds = logits.float().argmax(dim=-1)
                    valid = ym_v >= 0
                    val_corr += int(((preds == ym_v) & valid).sum().item())
                    val_tot += int(valid.sum().item())
                val_loss_sum += float(v_loss.item())
                val_nb += 1

        tr_loss = tr_loss_sum / max(1, tr_nb)
        val_loss = val_loss_sum / max(1, val_nb)
        val_acc = val_corr / max(1, val_tot)
        dt = time.perf_counter() - t_ep
        sched.step(val_loss)
        cur_lr = opt.param_groups[0]["lr"]

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            no_imp = 0
            torch.save({
                "model": base_model.state_dict(),
                "d_model": 384,
                "nhead": 8,
                "local_layers": 4,
                "squad_layers": 4,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch": ep,
            }, str(ckpt_path))
        else:
            no_imp += 1

        bc_hist.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4), "acc": round(val_acc, 4), "lr": cur_lr})
        msg = f"[BC v3 ep {ep:03d}] lr={cur_lr:.1e} tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% ({dt:.2f}s/ep)"
        print(msg, flush=True)
        _update_vis_bc(bc_hist, [msg], stage="bc_v3_training")

        if no_imp >= early_stop and cur_lr <= min_lr * 2.1:
            _update_vis_bc(bc_hist, [f"[BC v3 PLATEAU] best_val_loss={best_val_loss:.4f}"], stage="bc_v3_ready")
            break

    return ckpt_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=str(DATA_PATH))
    ap.add_argument("--out", type=str, default=str(CKPT_DIR / "giga_bc_v3.pt"))
    ap.add_argument("--warm-start", type=str, default="")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-epochs", type=int, default=120)
    ap.add_argument("--early-stop", type=int, default=14)
    args = ap.parse_args()
    train_bc_v3(
        data_path=pathlib.Path(args.data),
        out_ckpt=pathlib.Path(args.out),
        warm_start=pathlib.Path(args.warm_start) if args.warm_start else None,
        lr=args.lr,
        max_epochs=args.max_epochs,
        early_stop=args.early_stop,
    )
