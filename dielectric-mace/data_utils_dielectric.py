import json
from typing import Optional, List, Any, Tuple

import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from ase.neighborlist import neighbor_list
from ase.atoms import Atom
from ase.data import atomic_numbers
from tqdm import tqdm


_ATOM_FEATURE_DIM: int = -1


def initialize_atom_features(num_elements: int = 89) -> Tuple[None, int]:
    global _ATOM_FEATURE_DIM
    if _ATOM_FEATURE_DIM != -1:
        return None, _ATOM_FEATURE_DIM
    _ATOM_FEATURE_DIM = num_elements
    return None, _ATOM_FEATURE_DIM


def r_cut2d(radial_cutoff_base: float, ase_atoms_obj: Atom) -> float:
    if not ase_atoms_obj.pbc.any():
        return radial_cutoff_base
    return radial_cutoff_base


def _to_3x3_dielectric(dielectric_target: Any, dtype: torch.dtype) -> torch.Tensor:
    y = torch.tensor(dielectric_target, dtype=dtype)
    if y.shape == (3, 3):
        return y
    if y.shape == (6,):
        xx, yy, zz, yz, xz, xy = y.unbind(0)
        return torch.tensor(
            [
                [xx, xy, xz],
                [xy, yy, yz],
                [xz, yz, zz],
            ],
            dtype=dtype,
        )
    if y.numel() == 9:
        return y.reshape(3, 3)
    raise ValueError(f"Expected dielectric shape (3,3) or (6,), got {tuple(y.shape)}")


def create_pyg_data(
    pymatgen_structure: Structure,
    dielectric_target: Any,
    num_elements: int,
    radial_cutoff: float,
    dtype: torch.dtype,
) -> Data:
    ase_atoms = AseAtomsAdaptor.get_atoms(pymatgen_structure)

    atomic_nums = torch.tensor([atomic_numbers[s] for s in ase_atoms.get_chemical_symbols()], dtype=torch.long)
    x = F.one_hot(atomic_nums, num_classes=num_elements).to(dtype)
    pos = torch.tensor(ase_atoms.get_positions(), dtype=dtype)
    lattice = torch.tensor(ase_atoms.get_cell(complete=True).array, dtype=dtype)

    if len(ase_atoms) > 1:
        effective_cutoff = r_cut2d(radial_cutoff, ase_atoms)
        ase_atoms_for_nl = ase_atoms.copy()
        ase_atoms_for_nl.set_pbc(True)
        edge_src, edge_dst, edge_shift_raw = neighbor_list(
            "ijS", a=ase_atoms_for_nl, cutoff=effective_cutoff, self_interaction=False
        )
        edge_index = torch.stack([torch.from_numpy(edge_src), torch.from_numpy(edge_dst)], dim=0).long()
        edge_shift = torch.from_numpy(edge_shift_raw).to(dtype)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_shift = torch.empty((0, 3), dtype=dtype)

    y = _to_3x3_dielectric(dielectric_target, dtype).unsqueeze(0)

    data = Data(
        x=x,
        pos=pos,
        edge_index=edge_index,
        cell=lattice,
        shifts=edge_shift,
        y=y,
    )
    data.positions = pos
    data.atomic_numbers = atomic_nums
    data.node_attrs = x
    data.pbc = torch.tensor([True, True, True], dtype=torch.bool)
    return data


def load_dielectric_dataset(
    json_file_path: str,
    structure_key: str,
    dielectric_key: str,
    radial_cutoff: float,
    num_elements: int = 89,
    limit_n: Optional[int] = None,
    dtype: torch.dtype = torch.float32,
) -> List[Data]:
    _, num_elements_dim = initialize_atom_features(num_elements)

    with open(json_file_path, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    dataset = []

    # Format A: parallel lists, e.g. {"structure": [...], "electronic": [...]}.
    if (
        isinstance(full_data, dict)
        and structure_key in full_data
        and dielectric_key in full_data
        and isinstance(full_data[structure_key], list)
        and isinstance(full_data[dielectric_key], list)
    ):
        structure_dicts = full_data[structure_key]
        dielectric_tensors = full_data[dielectric_key]

        num_to_process = min(len(structure_dicts), len(dielectric_tensors))
        if limit_n is not None and limit_n >= 0:
            num_to_process = min(num_to_process, limit_n)

        for i in tqdm(range(num_to_process), desc="Converting dielectric dataset"):
            try:
                pymatgen_struct = Structure.from_dict(structure_dicts[i])
                dielectric_target = dielectric_tensors[i]
                data = create_pyg_data(
                    pymatgen_structure=pymatgen_struct,
                    dielectric_target=dielectric_target,
                    num_elements=num_elements_dim,
                    radial_cutoff=radial_cutoff,
                    dtype=dtype,
                )
                dataset.append(data)
            except Exception as e:
                print(f"Skipping index {i}: {e}")

        return dataset

    # Format B: MP-style dict by material id,
    # e.g. {"mp-xxxx": {"electronic": [[...]], "structure": {...}, ...}, ...}
    if isinstance(full_data, dict):
        entries = list(full_data.items())
        if limit_n is not None and limit_n >= 0:
            entries = entries[:limit_n]

        for material_id, record in tqdm(entries, desc="Converting dielectric dataset"):
            try:
                if not isinstance(record, dict):
                    continue
                if structure_key not in record or dielectric_key not in record:
                    continue

                pymatgen_struct = Structure.from_dict(record[structure_key])
                dielectric_target = record[dielectric_key]
                data = create_pyg_data(
                    pymatgen_structure=pymatgen_struct,
                    dielectric_target=dielectric_target,
                    num_elements=num_elements_dim,
                    radial_cutoff=radial_cutoff,
                    dtype=dtype,
                )
                data.material_id = str(material_id)
                dataset.append(data)
            except Exception as e:
                print(f"Skipping material {material_id}: {e}")

        if dataset:
            return dataset

    raise KeyError(
        f"Could not parse dataset format with structure_key='{structure_key}' and dielectric_key='{dielectric_key}'."
    )


class DielectricTensorScaler:
    def __init__(self, epsilon: float = 1e-8):
        self.mean = None
        self.std = None
        self.epsilon = epsilon

    def fit(self, dataset: List[Data]):
        if not dataset:
            raise ValueError("Cannot fit scaler on an empty dataset.")

        tensors = []
        for d in dataset:
            t = d.y.squeeze()
            if t.shape != (3, 3):
                raise ValueError(f"Expected (3,3), got {tuple(t.shape)}")
            tensors.append(t)

        all_y = torch.stack(tensors, dim=0)
        self.mean = all_y.mean(dim=0)
        self.std = all_y.std(dim=0)
        self.std[torch.abs(self.std) < self.epsilon] = 1.0
        return self

    def transform(self, data: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler is not fitted.")
        return (data - self.mean.to(data.device)) / self.std.to(data.device)

    def inverse_transform(self, data: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler is not fitted.")
        return data * self.std.to(data.device) + self.mean.to(data.device)

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, state):
        self.mean = state["mean"]
        self.std = state["std"]
