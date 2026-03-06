

import logging
from contextlib import contextmanager
from typing import Dict, Union

import numpy as np
import torch
from e3nn import o3
from e3nn.io import CartesianTensor

TensorDict = Dict[str, torch.Tensor]


def to_one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Generates one-hot encoding with <num_classes> classes from <indices>
    :param indices: (N x 1) tensor
    :param num_classes: number of classes
    :param device: torch device
    :return: (N x num_classes) tensor
    """
    shape = indices.shape[:-1] + (num_classes,)
    oh = torch.zeros(shape, device=indices.device).view(shape)

    # scatter_ is the in-place version of scatter
    oh.scatter_(dim=-1, index=indices, value=1)

    return oh.view(*shape)


def count_parameters(module: torch.nn.Module) -> int:
    return int(sum(np.prod(p.shape) for p in module.parameters()))


def tensor_dict_to_device(td: TensorDict, device: torch.device) -> TensorDict:
    return {k: v.to(device) if v is not None else None for k, v in td.items()}


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.cpu().detach().numpy()


def init_device(device_str: str) -> torch.device:
    if "cuda" in device_str:
        assert torch.cuda.is_available(), "No CUDA device available!"
        if ":" in device_str:
            # Check if the desired device is available
            assert int(device_str.split(":")[-1]) < torch.cuda.device_count()
        logging.info(
            f"CUDA version: {torch.version.cuda}, CUDA device: {torch.cuda.current_device()}"
        )
        torch.cuda.init()
        return torch.device(device_str)
    if device_str == "mps":
        assert torch.backends.mps.is_available(), "No MPS backend is available!"
        logging.info("Using MPS GPU acceleration")
        return torch.device("mps")
    if device_str == "xpu":
        torch.xpu.is_available()
        devices = torch.xpu.device_count()
        is_available = devices > 0
        assert is_available, logging.info("No XPU backend is available")
        torch.xpu.memory_stats()
        logging.info("Using XPU GPU acceleration")
        return torch.device("xpu")

    logging.info("Using CPU")
    return torch.device("cpu")


dtype_dict = {"float32": torch.float32, "float64": torch.float64}


def set_default_dtype(dtype: str) -> None:
    torch.set_default_dtype(dtype_dict[dtype])


def get_change_of_basis() -> torch.Tensor:
    return CartesianTensor("ij=ji").reduced_tensor_products().change_of_basis


def spherical_to_cartesian(t: torch.Tensor, change_of_basis: torch.Tensor):
    # Optionally handle device mismatch
    if change_of_basis.device != t.device:
        change_of_basis = change_of_basis.to(t.device)
    return torch.einsum("ijk,...i->...jk", change_of_basis, t)


def cartesian_to_spherical(t: torch.Tensor):
    """
    Convert cartesian notation to spherical notation
    """
    stress_cart_tensor = CartesianTensor("ij=ji")
    stress_rtp = stress_cart_tensor.reduced_tensor_products()
    return stress_cart_tensor.to_cartesian(t, rtp=stress_rtp)


def voigt_to_matrix(t: torch.Tensor):
    """
    Convert voigt notation to matrix notation
    :param t: (6,) tensor or (3, 3) tensor or (9,) tensor
    :return: (3, 3) tensor
    """
    if t.shape == (3, 3):
        return t
    if t.shape == (6,):
        return torch.tensor(
            [
                [t[0], t[5], t[4]],
                [t[5], t[1], t[3]],
                [t[4], t[3], t[2]],
            ],
            dtype=t.dtype,
        )
    if t.shape == (9,):
        return t.view(3, 3)

    raise ValueError(
        f"Stress tensor must be of shape (6,) or (3, 3), or (9,) but has shape {t.shape}"
    )


def init_wandb(project: str, entity: str, name: str, config: dict, directory: str):
    import wandb

    wandb.init(
        project=project,
        entity=entity,
        name=name,
        config=config,
        dir=directory,
        resume="allow",
    )


@contextmanager
def default_dtype(dtype: Union[torch.dtype, str]):
    """Context manager for configuring the default_dtype used by torch

    Args:
        dtype (torch.dtype|str): the default dtype to use within this context manager
    """
    init = torch.get_default_dtype()
    if isinstance(dtype, str):
        set_default_dtype(dtype)
    else:
        torch.set_default_dtype(dtype)

    yield

    torch.set_default_dtype(init)


def get_change_of_basis_rank3() -> torch.Tensor:
    """
    构造 仅 L=3 → 笛卡尔 Voigt(3x6) 的变换矩阵，形状 [A=7, 3, 6]。
    """
    cart = CartesianTensor("ijk")  # rank-3 张量
    rtp = cart.reduced_tensor_products()
    cob = rtp.change_of_basis  # [B, 3, 3, 3]
    irreps_out = rtp.irreps_out

    select_idx = []
    start = 0
    for mul, ir in irreps_out:
        dim = mul * ir.dim
        if ir.l == 3:
            select_idx.extend(range(start, start + dim))
        start += dim

    cob_sel = cob[select_idx, ...]
    cob_sym = 0.5 * (cob_sel + cob_sel.transpose(-1, -2))

    def jk_to_voigt(t3x3: torch.Tensor) -> torch.Tensor:
        xx = t3x3[..., 0, 0]
        yy = t3x3[..., 1, 1]
        zz = t3x3[..., 2, 2]
        yz = t3x3[..., 1, 2]
        xz = t3x3[..., 0, 2]
        xy = t3x3[..., 0, 1]
        return torch.stack([xx, yy, zz, yz, xz, xy], dim=-1)

    A = cob_sym.shape[0]
    out = []
    for a in range(A):
        row_list = []
        for i in range(3):
            row_list.append(jk_to_voigt(cob_sym[a, i, :, :]))
        out.append(torch.stack(row_list, dim=0))
    change_of_basis_rank3 = torch.stack(out, dim=0)

    return change_of_basis_rank3

def spherical_to_cartesian_rank3(change_of_basis: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if change_of_basis.device != t.device:
        change_of_basis = change_of_basis.to(t.device)
    return torch.einsum("ajk,...a->...jk", change_of_basis, t)

def spherical_to_cartesian(t: torch.Tensor, change_of_basis: torch.Tensor):
    if change_of_basis.device != t.device or change_of_basis.dtype != t.dtype:
        change_of_basis = change_of_basis.to(device=t.device, dtype=t.dtype)
    return torch.einsum("...ij,...i->...j", change_of_basis, t)
