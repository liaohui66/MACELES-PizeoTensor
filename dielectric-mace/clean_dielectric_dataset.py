import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
from pymatgen.core import Structure


def parse_supported_z(spec: str) -> Set[int]:
    """
    Parse syntax like:
      "1-88"
      "1-56,72-83"
      "1,6,8,14"
    """
    out: Set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(token))
    return out


def tensor_in_range(tensor, vmin: float, vmax: float) -> bool:
    arr = np.asarray(tensor, dtype=float)
    if arr.size == 0:
        return False
    if np.isnan(arr).any() or np.isinf(arr).any():
        return False
    return bool((arr >= vmin).all() and (arr <= vmax).all())


def get_atomic_numbers_from_structure(structure_dict) -> List[int]:
    s = Structure.from_dict(structure_dict)
    return [int(sp.Z) for sp in s.species]


def main():
    parser = argparse.ArgumentParser(description="Clean MP dielectric dataset with reproducible filters.")
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--report_json", default="")
    parser.add_argument("--structure_key", default="structure")

    parser.add_argument(
        "--range_keys",
        nargs="+",
        default=["electronic", "ionic", "total"],
        help="Tensor keys to apply range filter on (all must satisfy range).",
    )
    parser.add_argument("--value_min", type=float, default=-10.0)
    parser.add_argument("--value_max", type=float, default=100.0)

    parser.add_argument(
        "--supported_z",
        type=str,
        default="1-88",
        help="Supported atomic-number set, e.g. '1-88' or '1-56,72-83'.",
    )
    args = parser.parse_args()

    supported_z = parse_supported_z(args.supported_z)

    with open(args.input_json, "r", encoding="utf-8") as f:
        data: Dict[str, Dict] = json.load(f)

    kept: Dict[str, Dict] = {}
    drop_reasons = Counter()
    dropped_examples: Dict[str, List[str]] = {
        "missing_key": [],
        "out_of_range": [],
        "unsupported_element": [],
        "bad_structure": [],
    }

    for mid, rec in data.items():
        # 1) key existence
        needed = [args.structure_key] + args.range_keys
        missing = [k for k in needed if k not in rec]
        if missing:
            drop_reasons["missing_key"] += 1
            if len(dropped_examples["missing_key"]) < 20:
                dropped_examples["missing_key"].append(f"{mid}: missing {missing}")
            continue

        # 2) dielectric value range filter
        ok_range = True
        for k in args.range_keys:
            if not tensor_in_range(rec[k], args.value_min, args.value_max):
                ok_range = False
                break
        if not ok_range:
            drop_reasons["out_of_range"] += 1
            if len(dropped_examples["out_of_range"]) < 20:
                dropped_examples["out_of_range"].append(mid)
            continue

        # 3) supported element filter
        try:
            z_list = get_atomic_numbers_from_structure(rec[args.structure_key])
        except Exception as e:
            drop_reasons["bad_structure"] += 1
            if len(dropped_examples["bad_structure"]) < 20:
                dropped_examples["bad_structure"].append(f"{mid}: {e}")
            continue

        unsupported = sorted({z for z in z_list if z not in supported_z})
        if unsupported:
            drop_reasons["unsupported_element"] += 1
            if len(dropped_examples["unsupported_element"]) < 20:
                dropped_examples["unsupported_element"].append(f"{mid}: {unsupported}")
            continue

        kept[mid] = rec

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(kept, f)

    report = {
        "input_path": args.input_json,
        "output_path": args.output_json,
        "input_count": len(data),
        "kept_count": len(kept),
        "dropped_count": len(data) - len(kept),
        "drop_reasons": dict(drop_reasons),
        "filters": {
            "range_keys": args.range_keys,
            "value_min": args.value_min,
            "value_max": args.value_max,
            "supported_z_spec": args.supported_z,
        },
        "dropped_examples": dropped_examples,
    }

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"Input: {len(data)}")
    print(f"Kept: {len(kept)}")
    print(f"Dropped: {len(data) - len(kept)}")
    print(f"Reasons: {dict(drop_reasons)}")
    if args.report_json:
        print(f"Report: {args.report_json}")
    print(f"Cleaned dataset: {args.output_json}")


if __name__ == "__main__":
    main()
