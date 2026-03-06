# blocks.py — dielectric-mace local copy (only blocks needed by DielectricMACE)

from typing import Optional, Callable, Any, List, Tuple, Dict
from abc import abstractmethod, ABC
import torch
import torch.nn as nn  
from torch.nn import functional as F
from e3nn import o3
from e3nn import nn as e3nn_nn

# 使用包内相对导入
from .radial import (
    BesselBasis, GaussianBasis, ChebychevBasis, 
    PolynomialCutoff, AgnesiTransform, SoftTransform
)
from .utils import LAMMPS_MP
from .scatter import scatter_sum
from .irreps_tools import tp_out_irreps_with_instructions, reshape_irreps
from .wrapper_ops import (
    CuEquivarianceConfig,
    FullyConnectedTensorProduct,
    Linear,
    OEQConfig,
    SymmetricContractionWrapper,
    TensorProduct,
    TransposeIrrepsLayoutWrapper,
)
from .torch_tools import get_change_of_basis_rank3, spherical_to_cartesian_rank3

# =========================================================================
# MACE 核心 GNN 模块
# =========================================================================

class LinearNodeEmbeddingBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()
        self.linear = Linear(
            irreps_in=irreps_in, irreps_out=irreps_out, cueq_config=cueq_config
        )

    def forward(
        self,
        node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        return self.linear(node_attrs)


class RadialEmbeddingBlock(torch.nn.Module):
    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        radial_type: str = "bessel",
        distance_transform: str = "None",
        apply_cutoff: bool = True,
    ):
        super().__init__()
        if radial_type == "bessel":
            self.bessel_fn = BesselBasis(r_max=r_max, num_basis=num_bessel)
        elif radial_type == "gaussian":
            self.bessel_fn = GaussianBasis(r_max=r_max, num_basis=num_bessel)
        elif radial_type == "chebyshev":
            self.bessel_fn = ChebychevBasis(r_max=r_max, num_basis=num_bessel)
        
        if distance_transform == "Agnesi":
            self.distance_transform = AgnesiTransform()
        elif distance_transform == "Soft":
            self.distance_transform = SoftTransform()
            
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
        self.out_dim = num_bessel
        self.apply_cutoff = apply_cutoff

    def forward(
        self,
        edge_lengths: torch.Tensor,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ):
        cutoff = self.cutoff_fn(edge_lengths)
        if hasattr(self, "distance_transform"):
            edge_lengths = self.distance_transform(
                edge_lengths, node_attrs, edge_index, atomic_numbers
            )
        radial = self.bessel_fn(edge_lengths)
        if hasattr(self, "apply_cutoff"):
            if not self.apply_cutoff:
                return radial, cutoff
        return radial * cutoff, None


# -------------------- InteractionBlock 结构 --------------------

class BaseInteractionBlock(torch.nn.Module, ABC):
    def __init__(
        self,
        node_attrs_irreps: o3.Irreps,
        node_feats_irreps: o3.Irreps,
        edge_attrs_irreps: o3.Irreps,
        edge_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        hidden_irreps: o3.Irreps,
        avg_num_neighbors: float,
        edge_irreps: Optional[o3.Irreps] = None,
        radial_MLP: Optional[List[int]] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,
    ) -> None:
        super().__init__()
        self.node_attrs_irreps = node_attrs_irreps
        self.node_feats_irreps = node_feats_irreps
        self.edge_attrs_irreps = edge_attrs_irreps
        self.edge_feats_irreps = edge_feats_irreps
        self.target_irreps = target_irreps
        self.hidden_irreps = hidden_irreps
        self.avg_num_neighbors = avg_num_neighbors
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        if edge_irreps is None:
            edge_irreps = self.node_feats_irreps
        self.radial_MLP = radial_MLP
        self.edge_irreps = edge_irreps
        self.cueq_config = cueq_config
        self.oeq_config = oeq_config
        if self.oeq_config and self.oeq_config.conv_fusion:
            self.conv_fusion = self.oeq_config.conv_fusion
        if self.cueq_config and self.cueq_config.conv_fusion:
            self.conv_fusion = self.cueq_config.conv_fusion

    def handle_lammps(
        self,
        node_feats: torch.Tensor,
        lammps_class: Optional[Any],
        lammps_natoms: Tuple[int, int],
        first_layer: bool,
    ) -> torch.Tensor:
        if lammps_class is None or first_layer or torch.jit.is_scripting():
            return node_feats
        _, n_total = lammps_natoms
        pad = torch.zeros(
            (n_total, node_feats.shape[1]),
            dtype=node_feats.dtype,
            device=node_feats.device,
        )
        node_feats = torch.cat((node_feats, pad), dim=0)
        node_feats = LAMMPS_MP.apply(node_feats, lammps_class)
        return node_feats

    def truncate_ghosts(
        self, tensor: torch.Tensor, n_real: Optional[int] = None
    ) -> torch.Tensor:
        return tensor[:n_real] if n_real is not None else tensor

    @abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class InteractionBlock(BaseInteractionBlock):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._setup()

    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = e3nn_nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats, node_attrs)
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        message = self.linear(message) / self.avg_num_neighbors
        return (
            self.reshape(message),
            sc,
        )


nonlinearities = {1: torch.nn.functional.silu, -1: torch.tanh}


class EquivariantProductBasisBlock(torch.nn.Module):
    """Full-CG symmetric-contraction + equivariant projection."""

    def __init__(
        self,
        node_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        use_agnostic_product: bool = False,
        use_reduced_cg: Optional[bool] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config=None,
    ) -> None:
        super().__init__()
        self.use_sc = use_sc
        self.use_agnostic_product = use_agnostic_product
        self.cueq_config = cueq_config

        if self.use_agnostic_product:
            num_elements = 1

        self.symmetric_contractions = SymmetricContractionWrapper(
            irreps_in=node_feats_irreps,
            irreps_out=node_feats_irreps,
            correlation=correlation,
            num_elements=num_elements,
            use_reduced_cg=False,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )

        if hasattr(self.symmetric_contractions, "prod_irreps_out") and \
           (self.symmetric_contractions.prod_irreps_out is not None):
            self.prod_irreps_in = self.symmetric_contractions.prod_irreps_out
        else:
            self.prod_irreps_in = node_feats_irreps

        self.linear = Linear(
            self.prod_irreps_in,
            target_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )

        self._prod_bound = False
        self._dbg_printed = False

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: Optional[torch.Tensor],
        node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        use_cueq = False
        use_cueq_mul_ir = False
        if self.cueq_config is not None and self.cueq_config.enabled and (
            self.cueq_config.optimize_all or self.cueq_config.optimize_symmetric
        ):
            use_cueq = True
            if getattr(self.cueq_config, "layout_str", "mul_ir") == "mul_ir":
                use_cueq_mul_ir = True

        x = node_feats
        if use_cueq and use_cueq_mul_ir:
            x = torch.transpose(x, 1, 2)

        if use_cueq:
            idx = torch.nonzero(node_attrs)[:, 1].int()
            contracted = self.symmetric_contractions(x.flatten(1), idx)
        else:
            contracted = self.symmetric_contractions(x, node_attrs)

        if (not self._prod_bound):
            true_in_irreps = getattr(self.symmetric_contractions, "prod_irreps_out", None)
            if true_in_irreps is not None and self.linear.irreps_in.dim != true_in_irreps.dim:
                new_linear = Linear(
                    true_in_irreps,
                    self.linear.irreps_out,
                    internal_weights=True,
                    shared_weights=True,
                    cueq_config=self.cueq_config,
                ).to(device=contracted.device, dtype=contracted.dtype)
                self.linear = new_linear
            self._prod_bound = True

        if not self._dbg_printed:
            print(
                f"[DBG][Product] prod_in_irreps={self.prod_irreps_in} "
                f"(linear_in_dim={self.linear.irreps_in.dim} -> "
                f"linear_out_dim={self.linear.irreps_out.dim}), "
                f"contracted_last_dim={contracted.shape[-1]}"
            )
            self._dbg_printed = True

        assert contracted.shape[-1] == self.linear.irreps_in.dim, (
            f"[Product] contracted dim {contracted.shape[-1]} != "
            f"Linear.in dim {self.linear.irreps_in.dim}"
        )

        out = self.linear(contracted)
        if self.use_sc and (sc is not None):
            out = out + sc

        return out
