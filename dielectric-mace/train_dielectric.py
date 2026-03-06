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
from torch.optim.lr_scheduler import ReduceLROnPlateau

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
        return None, None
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
    parser = argparse.ArgumentParser(description="Dielectric-MACE single-GPU training")
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--structure_key", type=str, default="structure")
    parser.add_argument("--dielectric_key", type=str, default="electronic")
    parser.add_argument("--radial_cutoff", type=float, default=5.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_per_gpu", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="results_dielectric_mace")

    parser.add_argument("--encoder_lr", type=float, default=2e-4)
    parser.add_argument("--decoder_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--amp", type=str, default="bf16", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num_interactions", type=int, default=3)
    parser.add_argument("--hidden_irreps", type=str, default="128x0e + 128x0o + 128x1e + 128x1o + 64x2e + 64x2o")
    parser.add_argument("--cuda_alloc_conf", type=str, default="expandable_segments:True")

    args = parser.parse_args()

    if args.cuda_alloc_conf:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", args.cuda_alloc_conf)

    os.makedirs(args.save_dir, exist_ok=True)
    logger = setup_logging()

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
    if not full_dataset:
        logger.error("Dataset load failed or empty.")
        return

    if args.val_ratio < 0 or args.test_ratio < 0 or (args.val_ratio + args.test_ratio) >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and val_ratio + test_ratio < 1.0")

    holdout_ratio = args.val_ratio + args.test_ratio
    train_set, holdout_set = train_test_split(
        full_dataset,
        test_size=holdout_ratio,
        random_state=args.random_state,
    )

    if holdout_ratio > 0:
        test_fraction_in_holdout = args.test_ratio / holdout_ratio
        val_set, test_set = train_test_split(
            holdout_set,
            test_size=test_fraction_in_holdout,
            random_state=args.random_state,
        )
    else:
        val_set, test_set = [], []

    logger.info(
        f"Split sizes -> train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}"
    )

    scaler_y = DielectricTensorScaler().fit(train_set)
    torch.save(scaler_y.state_dict(), os.path.join(args.save_dir, "dielectric_scaler.pth"))

    for ds in (train_set, val_set, test_set):
        for d in ds:
            d.y = scaler_y.transform(d.y.squeeze()).unsqueeze(0)

    dl_kwargs = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        dl_kwargs.update(dict(persistent_workers=True, prefetch_factor=4))

    train_loader = DataLoader(train_set, batch_size=args.batch_per_gpu, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_set, batch_size=args.batch_per_gpu, shuffle=False, **dl_kwargs)
    test_loader = DataLoader(test_set, batch_size=args.batch_per_gpu, shuffle=False, **dl_kwargs) if len(test_set) > 0 else None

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
        cueq_config=None,
        oeq_config=None,
    ).to(device)

    if args.compile:
        logger.info("Compiling model with torch.compile")
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("readouts") or ".readouts." in name:
            dec_params.append(p)
        else:
            enc_params.append(p)

    optimizer = optim.AdamW([
        {"params": enc_params, "lr": args.encoder_lr, "weight_decay": args.weight_decay},
        {"params": dec_params, "lr": args.decoder_lr, "weight_decay": args.weight_decay},
    ])

    # We add a small warmup to the cosine scheduler
    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(current_step):
        warmup_steps = 1000
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, lr_lambda)
    
    # Improved scheduler: Cosine annealing with warmup often performs better than Plateau
    T_max = args.epochs
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=1e-6)
    
    # Use L1Loss directly for MAE optimization
    criterion = nn.L1Loss()

    best_val_mae = float("inf")

    total_steps = 0
    for epoch in range(args.epochs):
        model.train()
        train_norm_mae_sum, train_orig_mae_sum = 0.0, 0.0
        train_elems = 0
        train_oom_skips = 0

        for batch in train_loader:
            batch = ensure_batch(batch.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)

            try:
                ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast(device_type="cuda", enabled=False)
                with ctx:
                    pred = model(batch)["dielectric_tensor"]
                    target = _reshape_target(batch.y, batch.num_graphs)
                    loss = criterion(pred, target)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    optimizer.step()
                
                with torch.no_grad():
                    pred_detached = pred.detach()
                    target_detached = target.detach()
                    train_norm_mae_sum += F.l1_loss(pred_detached, target_detached, reduction="sum").item()

                    pred_orig = scaler_y.inverse_transform(pred_detached)
                    target_orig = scaler_y.inverse_transform(target_detached)
                    train_orig_mae_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
                    train_elems += target_detached.numel()

                if total_steps < 1000:
                    warmup_scheduler.step()
                total_steps += 1
            except RuntimeError as e:
                msg = str(e)
                if ("out of memory" in msg.lower()) or ("CUDACachingAllocator" in msg):
                    logger.warning(f"[OOM] Skipping one training batch: {msg[:180]}...")
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    train_oom_skips += 1
                    continue
                raise

        # Validation logic
        model.eval()
        val_norm_mae_sum, val_orig_mae_sum, val_elems = 0.0, 0.0, 0
        val_oom_skips = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = ensure_batch(batch.to(device, non_blocking=True))
                try:
                    ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast(device_type="cuda", enabled=False)
                    with ctx:
                        pred_norm = model(batch)["dielectric_tensor"]
                    target_norm = _reshape_target(batch.y, batch.num_graphs)

                    val_norm_mae_sum += F.l1_loss(pred_norm, target_norm, reduction="sum").item()

                    pred_orig = scaler_y.inverse_transform(pred_norm)
                    target_orig = scaler_y.inverse_transform(target_norm)

                    val_orig_mae_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
                    val_elems += target_orig.numel()
                except RuntimeError as e:
                    msg = str(e)
                    if ("out of memory" in msg.lower()) or ("CUDACachingAllocator" in msg):
                        logger.warning(f"[OOM] Skipping one validation batch: {msg[:180]}...")
                        torch.cuda.empty_cache()
                        val_oom_skips += 1
                        continue
                    raise

        avg_val_mae_norm = val_norm_mae_sum / max(1, val_elems)
        avg_val_mae_orig = val_orig_mae_sum / max(1, val_elems)

        dec_lr = optimizer.param_groups[1]["lr"]
        logger.info(
            f"Epoch {epoch+1:03d} | Train MAE(norm): {train_norm_mae_sum / max(1, train_elems):.6f} | "
            f"Train MAE(orig): {train_orig_mae_sum / max(1, train_elems):.6f} | "
            f"Val MAE(norm): {avg_val_mae_norm:.6f} | "
            f"Val MAE(orig): {avg_val_mae_orig:.6f} | Decoder LR: {dec_lr:.2e} | "
            f"OOM skips(train/val): {train_oom_skips}/{val_oom_skips}"
        )

        if avg_val_mae_orig < best_val_mae:
            best_val_mae = avg_val_mae_orig
            ckpt = os.path.join(args.save_dir, "best_dielectric_mace_state_dict.pth")
            base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save(base_model.state_dict(), ckpt)
            logger.info(f"New best checkpoint: {ckpt}")

        cosine_scheduler.step()

    logger.info(f"Training done. Best val MAE: {best_val_mae:.6f}")

    if test_loader is not None:
        best_path = os.path.join(args.save_dir, "best_dielectric_mace_state_dict.pth")
        if os.path.isfile(best_path):
            base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            state = torch.load(best_path, map_location=device)
            base_model.load_state_dict(state, strict=True)
            logger.info(f"Loaded best checkpoint for test evaluation: {best_path}")

        model.eval()
        test_norm_mae_sum, test_orig_mae_sum, test_elems = 0.0, 0.0, 0
        test_oom_skips = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = ensure_batch(batch.to(device, non_blocking=True))
                try:
                    ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast(device_type="cuda", enabled=False)
                    with ctx:
                        pred_norm = model(batch)["dielectric_tensor"]
                    target_norm = _reshape_target(batch.y, batch.num_graphs)

                    test_norm_mae_sum += F.l1_loss(pred_norm, target_norm, reduction="sum").item()

                    pred_orig = scaler_y.inverse_transform(pred_norm)
                    target_orig = scaler_y.inverse_transform(target_norm)
                    test_orig_mae_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
                    test_elems += target_orig.numel()
                except RuntimeError as e:
                    msg = str(e)
                    if ("out of memory" in msg.lower()) or ("CUDACachingAllocator" in msg):
                        logger.warning(f"[OOM] Skipping one test batch: {msg[:180]}...")
                        torch.cuda.empty_cache()
                        test_oom_skips += 1
                        continue
                    raise

        avg_test_mae_norm = test_norm_mae_sum / max(1, test_elems)
        avg_test_mae_orig = test_orig_mae_sum / max(1, test_elems)
        logger.info(
            f"Test MAE(norm): {avg_test_mae_norm:.6f} | "
            f"Test MAE(orig): {avg_test_mae_orig:.6f} | "
            f"OOM skips(test): {test_oom_skips}"
        )


if __name__ == "__main__":
    main()