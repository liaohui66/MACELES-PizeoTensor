import os
import time
import argparse
import logging
import sys
import warnings
from pathlib import Path

# Suppress TorchScript UserWarning
warnings.filterwarnings("ignore", message=".*The TorchScript type system doesn't support instance-level annotations on empty non-base types.*")

import torch

# Fix for PyTorch 2.6 default weights_only=True compatibility with e3nn
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from e3nn import o3
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mace_core.blocks import InteractionBlock
from dielectric_mace import DielectricMACE
from data_utils_dielectric import load_dielectric_dataset, DielectricTensorScaler


def setup_logging(log_dir: str = "logs"):
    logger = logging.getLogger("train_dielectric")
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    os.makedirs(log_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"train_dielectric_{ts}.txt"))
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    return logger


def ensure_batch(batch):
    if hasattr(batch, "x") and not hasattr(batch, "node_attrs"):
        batch.node_attrs = batch.x
    if hasattr(batch, "pos") and not hasattr(batch, "positions"):
        batch.positions = batch.pos
    if not hasattr(batch, "pbc"):
        batch.pbc = torch.tensor([True, True, True], dtype=torch.bool, device=batch.positions.device)
    if not hasattr(batch, "total_charge"):
        num_graphs = batch.ptr.numel() - 1 if hasattr(batch, "ptr") else batch.y.shape[0]
        batch.total_charge = torch.zeros(num_graphs, device=batch.positions.device)

    for k, v in batch.items():
        if torch.is_tensor(v) and v.dtype == torch.float64:
            setattr(batch, k, v.float())
    return batch


def select_amp(amp_arg: str):
    from torch.cuda.amp import GradScaler

    if amp_arg == "fp32":
        return torch.float32, None
    if amp_arg == "bf16":
        return torch.bfloat16, None
    if amp_arg == "fp16":
        return torch.float16, GradScaler()
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, GradScaler()


def _reshape_target(target: torch.Tensor, bsz: int) -> torch.Tensor:
    if target.dim() == 3 and target.size(0) == bsz and target.size(1) == 3 and target.size(2) == 3:
        return target
    if target.dim() == 2 and target.size(0) == bsz * 3 and target.size(1) == 3:
        return target.view(bsz, 3, 3)
    if target.dim() == 3 and target.size(0) == 1 and target.size(1) == 3 and target.size(2) == 3:
        return target.expand(bsz, -1, -1)
    raise ValueError(f"Unexpected target shape {tuple(target.shape)} for batch size {bsz}")


def main():
    parser = argparse.ArgumentParser(description="Dielectric-MACE single-GPU training (Optimized)")
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--structure_key", type=str, default="structure")
    parser.add_argument("--dielectric_key", type=str, default="electronic")
    parser.add_argument("--radial_cutoff", type=float, default=5.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_per_gpu", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="results_dielectric_mace_v3")

    parser.add_argument("--encoder_lr", type=float, default=2e-4)
    parser.add_argument("--decoder_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--amp", type=str, default="fp32", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num_interactions", type=int, default=4)
    # Increased representation capacity: parity included, higher channels
    parser.add_argument("--hidden_irreps", type=str, default="128x0e + 128x0o + 128x1e + 128x1o + 64x2e + 64x2o")
    parser.add_argument("--cuda_alloc_conf", type=str, default="expandable_segments:True")

    args = parser.parse_args()

    if args.cuda_alloc_conf:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", args.cuda_alloc_conf)

    os.makedirs(args.save_dir, exist_ok=True)
    logger = setup_logging(log_dir=os.path.join(args.save_dir, "logs"))

    assert torch.cuda.is_available(), "CUDA device not found."
    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    amp_dtype, scaler = select_amp(args.amp)
    logger.info(f"AMP mode: {args.amp} -> dtype={amp_dtype}, scaler={'Yes' if scaler is not None else 'No'}")

    logger.info("Loading dielectric dataset...")
    full_dataset = load_dielectric_dataset(
        json_file_path=args.train_json,
        structure_key=args.structure_key,
        dielectric_key=args.dielectric_key,
        radial_cutoff=args.radial_cutoff,
    )
    
    if args.test_ratio <= 0.0 or args.test_ratio >= 1.0:
        raise ValueError("--test_ratio must be in (0, 1).")
    if args.val_ratio < 0.0:
        raise ValueError("--val_ratio must be >= 0.")

    if args.val_ratio == 0.0:
        train_set, test_set = train_test_split(
            full_dataset, test_size=args.test_ratio
        )
        val_set = []
    else:
        holdout_ratio = args.val_ratio + args.test_ratio
        if holdout_ratio <= 0.0 or holdout_ratio >= 1.0:
            raise ValueError("--val_ratio + --test_ratio must be in (0, 1).")
        train_set, holdout_set = train_test_split(
            full_dataset, test_size=holdout_ratio
        )
        val_set, test_set = train_test_split(
            holdout_set, test_size=args.test_ratio/holdout_ratio
        )

    logger.info(f"Split sizes -> train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}")

    scaler_y = DielectricTensorScaler().fit(train_set)
    torch.save(scaler_y.state_dict(), os.path.join(args.save_dir, "dielectric_scaler.pth"))

    for ds in (train_set, val_set, test_set):
        for d in ds:
            d.y = scaler_y.transform(d.y.squeeze()).unsqueeze(0)

    dl_kwargs = dict(num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_per_gpu,
        shuffle=True,
        **dl_kwargs,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_per_gpu, shuffle=False, **dl_kwargs) if len(val_set) > 0 else None
    test_loader = DataLoader(test_set, batch_size=args.batch_per_gpu, shuffle=False, **dl_kwargs)

    model = DielectricMACE(
        r_max=args.radial_cutoff,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=3,
        num_interactions=args.num_interactions,
        num_elements=89,
        hidden_irreps=o3.Irreps(args.hidden_irreps),
        avg_num_neighbors=32.7,
        atomic_numbers=list(range(1, 90)),
        correlation=3,
        interaction_cls=InteractionBlock,
        interaction_cls_first=InteractionBlock,
    ).to(device)

    if args.compile:
        model = torch.compile(model)

    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("readouts") or ".readouts." in name:
            dec_params.append(p)
        else:
            enc_params.append(p)

    optimizer = optim.AdamW([
        {"params": enc_params, "lr": args.encoder_lr, "weight_decay": args.weight_decay},
        {"params": dec_params, "lr": args.decoder_lr, "weight_decay": args.weight_decay},
    ])

    warmup_steps = 1000
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    def warmup_lambda(step):
        return min(1.0, step / warmup_steps)
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

    criterion = nn.L1Loss()
    use_val = val_loader is not None
    best_metric_mae = float("inf")
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        train_loss_sum, train_orig_mae_sum, train_elems = 0.0, 0.0, 0
        
        for batch in train_loader:
            batch = ensure_batch(batch.to(device))
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast(device_type="cuda", enabled=(amp_dtype is not torch.float32), dtype=amp_dtype):
                pred = model(batch)["dielectric_tensor"]
                target = _reshape_target(batch.y, batch.num_graphs)
                loss = criterion(pred, target)

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            
            if global_step < warmup_steps:
                warmup_scheduler.step()
            global_step += 1

            with torch.no_grad():
                train_loss_sum += loss.item() * target.numel()
                pred_orig = scaler_y.inverse_transform(pred)
                target_orig = scaler_y.inverse_transform(target)
                train_orig_mae_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
                train_elems += target.numel()

        avg_train_mae = train_orig_mae_sum / max(1, train_elems)

        avg_val_mae = None
        if use_val:
            model.eval()
            val_orig_mae_sum, val_elems = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = ensure_batch(batch.to(device))
                    pred = model(batch)["dielectric_tensor"]
                    target = _reshape_target(batch.y, batch.num_graphs)
                    pred_orig = scaler_y.inverse_transform(pred)
                    target_orig = scaler_y.inverse_transform(target)
                    val_orig_mae_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
                    val_elems += target.numel()
            avg_val_mae = val_orig_mae_sum / max(1, val_elems)

        scheduler.step()

        if use_val:
            monitor_mae = avg_val_mae
            logger.info(f"Epoch {epoch+1:03d} | Train MAE: {avg_train_mae:.4f} | Val MAE: {avg_val_mae:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        else:
            monitor_mae = avg_train_mae
            logger.info(f"Epoch {epoch+1:03d} | Train MAE: {avg_train_mae:.4f} | Val MAE: N/A (val_ratio=0) | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if monitor_mae < best_metric_mae:
            best_metric_mae = monitor_mae
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))

    if use_val:
        logger.info(f"Final Best Val MAE: {best_metric_mae:.4f}")
    else:
        logger.info(f"Final Best Train MAE (val_ratio=0): {best_metric_mae:.4f}")

if __name__ == "__main__":
    main()
