from typing import Type, List, Optional, Callable, Dict, Any

import torch

# Fix for PyTorch 2.6 default weights_only=True compatibility with e3nn
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from mace_core.blocks import (
    InteractionBlock,
    LinearNodeEmbeddingBlock,
    RadialEmbeddingBlock,
    EquivariantProductBasisBlock,
)
from mace_core.wrapper_ops import Linear
from mace_core.utils import get_edge_vectors_and_lengths
from mace_core.scatter import scatter_sum, scatter_mean
from mace_core.torch_tools import get_change_of_basis


class DielectricReadoutBlock(torch.nn.Module):
    """
    Node-level dielectric readout.
    Output:
      - dielectric_tensor: [N, 3, 3] (symmetric)
      - dielectric_sh: [N, 6] (l=0 + l=2)
    """

    def __init__(
        self,
        irreps_in: o3.Irreps,
        scalar_mul: int = 16,
        tensor_mul: int = 8,
        scalar_latent: int = 128,
        cueq_config: Optional[Any] = None,
    ) -> None:
        super().__init__()

        self.scalar_irreps = o3.Irreps(f"{scalar_mul}x0e")
        self.tensor_irreps = o3.Irreps(f"{tensor_mul}x2e")

        self.scalar_proj = Linear(irreps_in, self.scalar_irreps, cueq_config=cueq_config)
        self.tensor_proj = Linear(irreps_in, self.tensor_irreps, cueq_config=cueq_config)

        self.l0_head = torch.nn.Sequential(
            torch.nn.Linear(self.scalar_irreps.dim, scalar_latent),
            torch.nn.SiLU(),
            torch.nn.Linear(scalar_latent, scalar_latent),
            torch.nn.SiLU(),
            torch.nn.Linear(scalar_latent, scalar_latent),
            torch.nn.SiLU(),
            torch.nn.Linear(scalar_latent, 1),
        )
        self.l2_head = torch.nn.Sequential(
            Linear(self.tensor_irreps, self.tensor_irreps, cueq_config=cueq_config),
            torch.nn.SiLU(),
            Linear(self.tensor_irreps, self.tensor_irreps, cueq_config=cueq_config),
            Linear(self.tensor_irreps, o3.Irreps("1x2e"), cueq_config=cueq_config),
        )

        self.register_buffer("change_of_basis_rank2", get_change_of_basis(), persistent=False)

    def forward(self, node_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        scalar_feats = self.scalar_proj(node_feats)
        tensor_feats = self.tensor_proj(node_feats)

        l0 = self.l0_head(scalar_feats)
        l2 = self.l2_head(tensor_feats)

        dielectric_sh = torch.cat([l0, l2], dim=-1)
        cob = self.change_of_basis_rank2.to(device=dielectric_sh.device, dtype=dielectric_sh.dtype)
        dielectric_tensor = torch.einsum("aij,...a->...ij", cob, dielectric_sh)
        dielectric_tensor = 0.5 * (dielectric_tensor + dielectric_tensor.transpose(-1, -2))

        return {
            "dielectric_tensor": dielectric_tensor,
            "dielectric_sh": dielectric_sh,
        }


class DielectricMACE(torch.nn.Module):
    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        max_ell: int,
        interaction_cls: Type[InteractionBlock],
        interaction_cls_first: Type[InteractionBlock],
        num_interactions: int,
        num_elements: int,
        hidden_irreps: o3.Irreps,
        avg_num_neighbors: float,
        atomic_numbers: List[int],
        correlation: int,
        apply_cutoff: bool = True,
        distance_transform: str = "None",
        radial_type: Optional[str] = "bessel",
        radial_MLP: Optional[List[int]] = None,
        cueq_config: Optional[Dict[str, Any]] = None,
        oeq_config: Optional[Dict[str, Any]] = None,
        edge_irreps: Optional[o3.Irreps] = None,
    ):
        super().__init__()

        self.register_buffer("atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.int64))

        node_attr_irreps = o3.Irreps([(num_elements, (0, 1))])
        node_feats_irreps = o3.Irreps([(hidden_irreps.count(o3.Irrep(0, 1)), (0, 1))])

        self.node_embedding = LinearNodeEmbeddingBlock(
            irreps_in=node_attr_irreps,
            irreps_out=node_feats_irreps,
        )

        self.radial_embedding = RadialEmbeddingBlock(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            radial_type=radial_type,
            apply_cutoff=apply_cutoff,
            distance_transform=distance_transform,
        )

        edge_feats_irreps = o3.Irreps(f"{self.radial_embedding.out_dim}x0e")
        sh_irreps = o3.Irreps.spherical_harmonics(max_ell)
        num_features = hidden_irreps.count(o3.Irrep(0, 1))
        interaction_irreps = (sh_irreps * num_features).sort()[0].simplify()

        self.spherical_harmonics = o3.SphericalHarmonics(
            sh_irreps,
            normalize=True,
            normalization="component",
        )

        if radial_MLP is None:
            radial_MLP = [64, 64, 64]

        self.interactions = torch.nn.ModuleList()
        self.products = torch.nn.ModuleList()
        self.readouts = torch.nn.ModuleList()

        first_inter = interaction_cls_first(
            node_attrs_irreps=node_attr_irreps,
            node_feats_irreps=node_feats_irreps,
            edge_attrs_irreps=sh_irreps,
            edge_feats_irreps=edge_feats_irreps,
            target_irreps=interaction_irreps,
            hidden_irreps=hidden_irreps,
            avg_num_neighbors=avg_num_neighbors,
            radial_MLP=radial_MLP,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
            edge_irreps=edge_irreps,
        )
        self.interactions.append(first_inter)

        use_sc_first = "Residual" in str(interaction_cls_first)
        self.products.append(
            EquivariantProductBasisBlock(
                node_feats_irreps=first_inter.target_irreps,
                target_irreps=hidden_irreps,
                correlation=correlation,
                num_elements=num_elements,
                use_sc=use_sc_first,
                use_reduced_cg=True,
                cueq_config=cueq_config,
                oeq_config=oeq_config,
            )
        )
        self.readouts.append(
            DielectricReadoutBlock(
                hidden_irreps,
                scalar_mul=32,
                tensor_mul=16,
                scalar_latent=256,
                cueq_config=cueq_config,
            )
        )

        for _ in range(num_interactions - 1):
            self.interactions.append(
                interaction_cls(
                    node_attrs_irreps=node_attr_irreps,
                    node_feats_irreps=hidden_irreps,
                    edge_attrs_irreps=sh_irreps,
                    edge_feats_irreps=edge_feats_irreps,
                    target_irreps=interaction_irreps,
                    hidden_irreps=hidden_irreps,
                    avg_num_neighbors=avg_num_neighbors,
                    radial_MLP=radial_MLP,
                    cueq_config=cueq_config,
                    oeq_config=oeq_config,
                    edge_irreps=edge_irreps,
                )
            )
            self.products.append(
                EquivariantProductBasisBlock(
                    node_feats_irreps=interaction_irreps,
                    target_irreps=hidden_irreps,
                    correlation=correlation,
                    num_elements=num_elements,
                    use_sc=True,
                    use_reduced_cg=True,
                    cueq_config=cueq_config,
                    oeq_config=oeq_config,
                )
            )
            self.readouts.append(
                DielectricReadoutBlock(
                    hidden_irreps,
                    scalar_mul=32,
                    tensor_mul=16,
                    scalar_latent=256,
                    cueq_config=cueq_config,
                )
            )

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        num_graphs = data["ptr"].numel() - 1

        node_feats = self.node_embedding(data["node_attrs"])
        vectors, lengths = get_edge_vectors_and_lengths(
            positions=data["positions"],
            edge_index=data["edge_index"],
            shifts=data["shifts"],
        )
        edge_attrs = self.spherical_harmonics(vectors)
        edge_out = self.radial_embedding(lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers)
        edge_feats, cutoff = edge_out if isinstance(edge_out, tuple) and len(edge_out) == 2 else (edge_out, None)
        if cutoff is None:
            cutoff = torch.ones_like(lengths)

        dielectric_layers = []
        dielectric_sh_layers = []

        for interaction, product, readout in zip(self.interactions, self.products, self.readouts):
            node_feats_inter, sc = interaction(
                node_attrs=data["node_attrs"],
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
            )
            # Ensure dtypes match for JIT/e3nn operations
            node_feats_inter = node_feats_inter.to(node_feats.dtype)
            if sc is not None:
                sc = sc.to(node_feats.dtype)
            node_feats = product(node_feats=node_feats_inter, sc=sc, node_attrs=data["node_attrs"])
            out = readout(node_feats)
            dielectric_layers.append(out["dielectric_tensor"])
            dielectric_sh_layers.append(out["dielectric_sh"])

        atomic_dielectric = torch.stack(dielectric_layers, dim=0).sum(dim=0)
        atomic_dielectric_sh = torch.stack(dielectric_sh_layers, dim=0).sum(dim=0)

        total_dielectric = scatter_mean(
            src=atomic_dielectric,
            index=data["batch"],
            dim=0,
            dim_size=num_graphs,
        )
        total_dielectric_sh = scatter_mean(
            src=atomic_dielectric_sh,
            index=data["batch"],
            dim=0,
            dim_size=num_graphs,
        )

        return {
            "dielectric_tensor": total_dielectric,
            "dielectric_sh": total_dielectric_sh,
        }
