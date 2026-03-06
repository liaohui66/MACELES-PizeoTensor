import argparse
import csv
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch

# Fix for PyTorch 2.6 default weights_only=True compatibility with e3nn
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

import torch.nn.functional as F
from e3nn import o3
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mace_core.blocks import InteractionBlock
from dielectric_mace import DielectricMACE
from data_utils_dielectric import load_dielectric_dataset, DielectricTensorScaler


def ensure_batch(batch):
    if hasattr(batch, "x") and not hasattr(batch, "node_attrs"):
        batch.node_attrs = batch.x
    if hasattr(batch, "pos") and not hasattr(batch, "positions"):
        batch.positions = batch.pos
    if not hasattr(batch, "pbc"):
        batch.pbc = torch.tensor([True, True, True], dtype=torch.bool, device=batch.positions.device)
    if not hasattr(batch, "total_charge"):
        if hasattr(batch, "num_graphs"):
            num_graphs = int(batch.num_graphs)
        elif hasattr(batch, "ptr"):
            num_graphs = batch.ptr.numel() - 1
        else:
            num_graphs = batch.y.shape[0]
        batch.total_charge = torch.zeros(num_graphs, device=batch.positions.device)

    for k, v in batch.items():
        if torch.is_tensor(v) and v.dtype == torch.float64:
            setattr(batch, k, v.float())
    return batch


def _reshape_target(target: torch.Tensor, bsz: int) -> torch.Tensor:
    if target.dim() == 3 and target.size(0) == bsz and target.size(1) == 3 and target.size(2) == 3:
        return target
    if target.dim() == 2 and target.size(0) == bsz * 3 and target.size(1) == 3:
        return target.view(bsz, 3, 3)
    if target.dim() == 3 and target.size(0) == 1 and target.size(1) == 3 and target.size(2) == 3:
        return target.expand(bsz, -1, -1)
    raise ValueError(f"Unexpected target shape {tuple(target.shape)} for batch size {bsz}")


def flatten_3x3(prefix: str, tensor_3x3):
    out = {}
    names = [
        (0, 0, "xx"), (0, 1, "xy"), (0, 2, "xz"),
        (1, 0, "yx"), (1, 1, "yy"), (1, 2, "yz"),
        (2, 0, "zx"), (2, 1, "zy"), (2, 2, "zz"),
    ]
    for i, j, n in names:
        out[f"{prefix}_{n}"] = float(tensor_3x3[i][j])
    return out


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Evaluate best dielectric model on test split and export predictions.")
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--out_csv", type=str, default="test_predictions_vs_true.csv")

    parser.add_argument("--structure_key", type=str, default="structure")
    parser.add_argument("--dielectric_key", type=str, default="electronic")
    parser.add_argument("--radial_cutoff", type=float, default=5.0)

    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument("--batch_per_gpu", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--num_interactions", type=int, default=3)
    # Match the optimized model irreps
    parser.add_argument("--hidden_irreps", type=str, default="128x0e + 128x0o + 128x1e + 128x1o + 64x2e + 64x2o")
    parser.add_argument("--amp", type=str, default="fp32", choices=["bf16", "fp16", "fp32"])

    args = parser.parse_args()

    set_global_seed(args.random_state)

    assert torch.cuda.is_available(), "CUDA device not found."
    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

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
        _, test_set = train_test_split(
            full_dataset,
            test_size=args.test_ratio,
            random_state=args.random_state,
        )
    else:
        holdout_ratio = args.val_ratio + args.test_ratio
        if holdout_ratio <= 0.0 or holdout_ratio >= 1.0:
            raise ValueError("--val_ratio + --test_ratio must be in (0, 1).")
        _, holdout_set = train_test_split(
            full_dataset,
            test_size=holdout_ratio,
            random_state=args.random_state,
        )
        test_fraction_in_holdout = args.test_ratio / holdout_ratio
        _, test_set = train_test_split(
            holdout_set,
            test_size=test_fraction_in_holdout,
            random_state=args.random_state,
        )

    scaler = DielectricTensorScaler()
    scaler_path = os.path.join(args.save_dir, "dielectric_scaler.pth")
    scaler.load_state_dict(torch.load(scaler_path, map_location="cpu", weights_only=True))

    for d in test_set:
        d.y = scaler.transform(d.y.squeeze()).unsqueeze(0)

    dl_kwargs = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        dl_kwargs.update(dict(persistent_workers=True, prefetch_factor=4))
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

    # Warm-up pass to trigger possible dynamic rebinding in product blocks
    # before loading trained weights.
    warmup_batch = next(iter(test_loader))
    warmup_batch = ensure_batch(warmup_batch.to(device, non_blocking=True))
    with torch.no_grad():
        _ = model(warmup_batch)

    best_path = os.path.join(args.save_dir, "best_model.pth")
    state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    rows = []
    mae_norm_sum, mae_orig_sum, num_elems = 0.0, 0.0, 0
    sample_idx = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = ensure_batch(batch.to(device, non_blocking=True))

            ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast(device_type="cuda", enabled=False)
            with ctx:
                pred_norm = model(batch)["dielectric_tensor"]

            target_norm = _reshape_target(batch.y, batch.num_graphs)
            pred_orig = scaler.inverse_transform(pred_norm)
            target_orig = scaler.inverse_transform(target_norm)

            mae_norm_sum += F.l1_loss(pred_norm, target_norm, reduction="sum").item()
            mae_orig_sum += F.l1_loss(pred_orig, target_orig, reduction="sum").item()
            num_elems += target_orig.numel()

            bsz = batch.num_graphs
            material_ids = getattr(batch, "material_id", None)
            for i in range(bsz):
                pred_i = pred_orig[i].detach().cpu().tolist()
                true_i = target_orig[i].detach().cpu().tolist()
                sample_mae = F.l1_loss(
                    pred_orig[i], target_orig[i], reduction="mean"
                ).item()

                if material_ids is not None and len(material_ids) > i:
                    material_id = str(material_ids[i])
                else:
                    material_id = f"sample_{sample_idx}"

                row = {
                    "index": sample_idx,
                    "material_id": material_id,
                    "sample_mae_orig": float(sample_mae),
                }
                row.update(flatten_3x3("pred", pred_i))
                row.update(flatten_3x3("true", true_i))
                rows.append(row)
                sample_idx += 1

    avg_norm = mae_norm_sum / max(1, num_elems)
    avg_orig = mae_orig_sum / max(1, num_elems)

    out_csv = args.out_csv
    if not os.path.isabs(out_csv):
        out_csv = os.path.join(args.save_dir, out_csv)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = [
        "index", "material_id", "sample_mae_orig",
        "pred_xx", "pred_xy", "pred_xz", "pred_yx", "pred_yy", "pred_yz", "pred_zx", "pred_zy", "pred_zz",
        "true_xx", "true_xy", "true_xz", "true_yx", "true_yy", "true_yz", "true_zx", "true_zy", "true_zz",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Test MAE(norm): {avg_norm:.6f}")
    print(f"Test MAE(orig): {avg_orig:.6f}")
    print(f"Saved per-sample comparison CSV: {out_csv}")


if __name__ == "__main__":
    main()
