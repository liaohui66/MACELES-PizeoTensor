# mace_core — MACE基础模块的本地副本（供 dielectric-mace 独立使用）
#
# 从上级 piezomace-v1 项目中提取的核心模块，
# 内部已改为包内相对导入，不再依赖 sys.path hack。

from .scatter import scatter_sum, scatter_mean, scatter_std
from .cg import U_matrix_real, O3_e3nn
from .torch_tools import (
    get_change_of_basis,
    get_change_of_basis_rank3,
    spherical_to_cartesian,
    spherical_to_cartesian_rank3,
    to_one_hot,
    count_parameters,
    set_seeds,
    to_numpy,
    init_device,
    set_default_dtype,
    voigt_to_matrix,
)
from .utils import get_edge_vectors_and_lengths, LAMMPS_MP
from .radial import (
    BesselBasis,
    GaussianBasis,
    ChebychevBasis,
    PolynomialCutoff,
    AgnesiTransform,
    SoftTransform,
    RadialMLP,
)
from .irreps_tools import tp_out_irreps_with_instructions, reshape_irreps, linear_out_irreps
from .wrapper_ops import (
    CuEquivarianceConfig,
    OEQConfig,
    Linear,
    TensorProduct,
    FullyConnectedTensorProduct,
    SymmetricContractionWrapper,
    TransposeIrrepsLayoutWrapper,
)
from .symmetric_contraction import SymmetricContraction
from .blocks import (
    LinearNodeEmbeddingBlock,
    RadialEmbeddingBlock,
    InteractionBlock,
    EquivariantProductBasisBlock,
)
