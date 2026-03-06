from typing import Tuple, Optional
import torch
from .scatter import scatter_sum

def get_edge_vectors_and_lengths(
    positions: torch.Tensor,  # [n_nodes, 3]
    edge_index: torch.Tensor,  # [2, n_edges]
    shifts: torch.Tensor,  # [n_edges, 3]
    normalize: bool = False,
    eps: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sender = edge_index[0]
    receiver = edge_index[1]
    vectors = positions[receiver] - positions[sender] + shifts  # [n_edges, 3]
    lengths = torch.linalg.norm(vectors, dim=-1, keepdim=True)  # [n_edges, 1]
    if normalize:
        vectors_normed = vectors / (lengths + eps)
        return vectors_normed, lengths

    return vectors, lengths

def compute_fixed_charge_dipole_polar(
    charges: torch.Tensor,
    positions: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    mu = positions * charges.unsqueeze(
        -1
    )  # / (1e-11 / c / e)  # [N_atoms,3] = 0.20819...
    return scatter_sum(src=mu, index=batch.unsqueeze(-1), dim=0, dim_size=num_graphs)

# pylint: disable=abstract-method, arguments-differ
class LAMMPS_MP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        feats, data = args  # unpack
        ctx.vec_len = feats.shape[-1]
        ctx.data = data
        out = torch.empty_like(feats)
        data.forward_exchange(feats, out, ctx.vec_len)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad,) = grad_outputs  # unpack
        gout = torch.empty_like(grad)
        ctx.data.reverse_exchange(grad, gout, ctx.vec_len)
        return gout, None
    
def compute_dielectric_gradients(
    dielectric: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[torch.tensor, torch.tensor]:
    dielectric_flatten = dielectric.view(-1)

    def get_vjp(v):
        return torch.autograd.grad(
            dielectric_flatten,
            positions,
            v,
            retain_graph=True,
            create_graph=True,
            allow_unused=False,
        )

    try:
        I_N = torch.eye(dielectric.shape[-1]).to(dielectric.device)
        gradient = torch.vmap(get_vjp, in_dims=0, out_dims=0)(I_N)[0]
    except RuntimeError:
        gradient = compute_dielectric_gradients_loop(dielectric, positions).detach()
    if gradient is None:
        return torch.zeros((positions.shape[0], dielectric.shape[-1], 3))
    return gradient

def compute_dielectric_gradients_loop(
    dielectric: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    gradients = []
    for i in range(dielectric.shape[-1]):
        grad_elem = dielectric[:, i]
        hess_row = torch.autograd.grad(
            grad_elem,
            positions,
            retain_graph=True,
            create_graph=True,
            allow_unused=False,
        )[0]
        gradients.append(hess_row)
    gradients = torch.stack(gradients)
    return gradients

def compute_gradient_loop(
    target: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    gradients = []
    for i in range(target.shape[-1]):
        grad_elem = target[:, i]
        hess_row = torch.autograd.grad(
            grad_elem,
            positions,
            torch.ones_like(grad_elem).to(positions.device),
            retain_graph=True,
            create_graph=True,
            allow_unused=False,
        )[0]
        gradients.append(hess_row)
    return torch.stack(gradients)


def compute_general_gradients(
    target: torch.Tensor,
    positions: torch.Tensor,
) -> Optional[torch.Tensor]:
    if positions.grad_fn is None:
        return None 
    
    target_flatten = target.view(-1)
    D = target.shape[-1]
    
    if hasattr(torch, 'vmap'):
        def get_vjp(v):
            return torch.autograd.grad(
                target_flatten,
                positions,
                v.repeat(target.shape[0]),
                retain_graph=True,
                create_graph=True,
                allow_unused=False,
            )[0]
        
        I_D = torch.eye(D).to(target.device)
        
        try:
             raise RuntimeError("Forcing loop fallback for custom MACE implementation.")
        except RuntimeError:
            gradient_transposed = compute_gradient_loop(target, positions).detach()
            return gradient_transposed.permute(1, 0, 2)
    
    gradient_transposed = compute_gradient_loop(target, positions).detach()
    return gradient_transposed.permute(1, 0, 2)


def compute_piezo_gradients(
    piezo: torch.Tensor,
    positions: torch.Tensor,
) -> Optional[torch.Tensor]:
    piezo_flatten = piezo.flatten(start_dim=1)
    gradient = compute_general_gradients(piezo_flatten, positions)
    if gradient is None:
        return None
    return gradient

def compute_dielectric_gradients(
    dielectric: torch.Tensor,
    positions: torch.Tensor,
) -> Optional[torch.Tensor]:
    return compute_general_gradients(dielectric, positions)
