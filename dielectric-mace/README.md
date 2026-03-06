# dielectric-mace

A minimal MACE-style dielectric tensor predictor (`3x3`) scaffold built from your existing `piezomace-v1` components.

## Included files

- `dielectric_mace.py`: `DielectricMACE` + `DielectricReadoutBlock`
- `data_utils_dielectric.py`: JSON -> PyG dataset + scaler
- `train_dielectric.py`: single-GPU training entry script

## Expected JSON keys

By default the training script expects:

- `structure`: list of pymatgen structure dicts
- `dielectric_tensor`: list of dielectric targets

Each dielectric target can be:

- a `3x3` matrix, or
- a Voigt-like `6` vector ordered as `(xx, yy, zz, yz, xz, xy)`

## Run

From workspace root (`piezomace-v1`):

```powershell
python dielectric-mace/train_dielectric.py --train_json your_data.json --structure_key structure --dielectric_key dielectric_tensor --save_dir results_dielectric_mace
```

From `dielectric-mace/` directory:

```powershell
python train_dielectric.py --train_json C:/Users/LH/Desktop/dielectric-pred/dielectric-pred/data/mp_dielectric.json --structure_key structure --dielectric_key electronic --save_dir ../results_dielectric_mace
```

`train_dielectric.py` and `dielectric_mace.py` automatically add the parent project path to `sys.path`, so shared modules such as `blocks.py` are importable without copying files.

## Notes

- Uses full-CG product block (`use_reduced_cg=False`) through existing `EquivariantProductBasisBlock`.
- Readout maps node features to rank-2 spherical components `(l=0 + l=2)` and converts to symmetric `3x3` dielectric tensor.
- Loss is computed in normalized space; validation MAE is reported in original space.
- Dataset split is explicit train/val/test using `--val_ratio` and `--test_ratio` (defaults: `0.1`, `0.1`, so train is `0.8`).
- After training, script loads the best checkpoint and reports final test metrics (`Test MAE(norm/orig)`).
