
import sys
import os
import torch
# PyTorch 2.6+ 兼容性修复，必须在任何 torch 加载之前运行
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

import numpy as np
from e3nn import o3
from torch_geometric.data import Data
from ase import Atoms
from ase.neighborlist import neighbor_list
from ase.data import atomic_numbers

# ================= 配置路径 =================
# 添加 piezomace-v1 根目录和 dielectric-mace 子目录到系统路径
PIEZO_ROOT = "/home/liaohui/桌面/piezomace-v1"
DIELECTRIC_MACE_DIR = os.path.join(PIEZO_ROOT, "dielectric-mace")

if PIEZO_ROOT not in sys.path:
    sys.path.insert(0, PIEZO_ROOT)
if DIELECTRIC_MACE_DIR not in sys.path:
    sys.path.insert(0, DIELECTRIC_MACE_DIR)

# 尝试导入依赖项
try:
    from dielectric_mace import DielectricMACE
    from blocks import InteractionBlock
    from data_utils_dielectric import DielectricTensorScaler
except ImportError as e:
    print(f"ERROR: Failed to import dielectric model components: {e}")
    print(f"Current sys.path: {sys.path}")
    raise e

# ================= 数据转换工具 =================
def r_cut2d(radial_cutoff_base, ase_atoms_obj):
    if not ase_atoms_obj.pbc.any():
        return radial_cutoff_base
    return radial_cutoff_base

def ase_to_pyg_data(ase_atoms, num_elements=89, radial_cutoff=5.0, device="cpu"):
    """
    将 ASE Atoms 对象转换为 PyTorch Geometric Data 对象，
    适配 DielectricMACE 模型的输入格式。
    """
    # 提取原子序数
    atomic_nums = torch.tensor([atomic_numbers[s] for s in ase_atoms.get_chemical_symbols()], dtype=torch.long)
    
    # 构建节点特征 (One-hot encoding)
    x = torch.nn.functional.one_hot(atomic_nums, num_classes=num_elements).float()
    
    pos = torch.tensor(ase_atoms.get_positions(), dtype=torch.float32)
    
    # 处理晶胞信息
    if ase_atoms.pbc.any():
        lattice = torch.tensor(ase_atoms.get_cell(complete=True).array, dtype=torch.float32)
    else:
        # 如果是非周期性体系，可以用单位矩阵代替或留空，视模型需求而定
        lattice = torch.eye(3, dtype=torch.float32)

    # 计算邻居列表
    if len(ase_atoms) > 1:
        effective_cutoff = r_cut2d(radial_cutoff, ase_atoms)
        ase_atoms_for_nl = ase_atoms.copy()
        
        # 确保 PBC 设置正确以计算邻居
        if ase_atoms.pbc.any():
            ase_atoms_for_nl.set_pbc(True)
            
        edge_src, edge_dst, edge_shift_raw = neighbor_list(
            "ijS", a=ase_atoms_for_nl, cutoff=effective_cutoff, self_interaction=False
        )
        edge_index = torch.stack([torch.from_numpy(edge_src), torch.from_numpy(edge_dst)], dim=0).long()
        edge_shift = torch.from_numpy(edge_shift_raw).float()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_shift = torch.empty((0, 3), dtype=torch.float32)

    # 构造 PyG Data 对象
    data = Data(
        x=x,
        pos=pos,
        edge_index=edge_index,
        cell=lattice,
        shifts=edge_shift,
    )
    
    # 添加模型需要的额外属性
    data.positions = pos
    data.atomic_numbers = atomic_nums
    data.node_attrs = x
    data.pbc = torch.tensor([True, True, True], dtype=torch.bool) # 假设三维周期性
    
    # 添加 batch 属性 (如果是一个样本，batch是全0向量)
    data.batch = torch.zeros(len(ase_atoms), dtype=torch.long)
    data.ptr = torch.tensor([0, len(ase_atoms)], dtype=torch.long)
    
    return data.to(device)

# ================= 预测器类 =================
class DielectricPredictor:
    def __init__(self, model_dir, device="cuda"):
        self.device = device
        self.model_dir = model_dir
        self.radial_cutoff = 5.0  # 默认值
        self.num_elements = 89    # 默认值
        self._load_model()

    def _load_model(self):
        model_path = os.path.join(self.model_dir, "best_model.pth")
        scaler_path = os.path.join(self.model_dir, "dielectric_scaler.pth")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

        # 初始化模型架构（参数与 train_dielectric.py 中默认值一致）
        self.model = DielectricMACE(
            r_max=5.0,
            num_bessel=8,
            num_polynomial_cutoff=6,
            max_ell=3,
            num_interactions=3,
            num_elements=self.num_elements,
            hidden_irreps=o3.Irreps("128x0e + 128x0o + 128x1e + 128x1o + 64x2e + 64x2o"),  # 与 checkpoint 匹配
            avg_num_neighbors=32.7,
            atomic_numbers=list(range(1, 90)),
            correlation=3,
            interaction_cls=InteractionBlock,
            interaction_cls_first=InteractionBlock,
            cueq_config=None,
            oeq_config=None,
        ).to(self.device)

        # 关键修复：直接将 product block 的 linear 层替换为正确尺寸。
        # 原因：checkpoint 保存时 linear.irreps_in = interaction_irreps (dim=2048, weight=[40960])，
        # 但当前代码初始化为 prod_irreps_out (dim=956, weight=[13632])。
        # 依赖动态 rebinding 的方式在 multiprocessing worker 中不可靠（MACECalculator 会把
        # default_dtype 改为 float64，导致 dummy forward 发生 dtype 不匹配而悄悄失败）。
        self._fix_product_linear_shapes()

        # 加载权重（strict=False 跳过 _w3j_* 等 CG 系数 buffer，这些由模型初始化时确定性生成）
        state_dict = torch.load(model_path, map_location=self.device)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        non_w3j_missing = [k for k in missing if "_w3j_" not in k]
        if non_w3j_missing:
            print(f"  [DielectricPredictor] WARNING - unexpected missing keys: {non_w3j_missing}")
        self.model.eval()

        # 加载 Scaler
        self.scaler = DielectricTensorScaler()
        scaler_state = torch.load(scaler_path, map_location=self.device)
        self.scaler.load_state_dict(scaler_state)

    def _fix_product_linear_shapes(self):
        """
        直接将 model.products 中每个 EquivariantProductBasisBlock 的 linear 层
        替换为正确 irreps_in 的版本（interaction_irreps = 128x0e+128x1o+128x2e+128x3o）。

        背景：
          - DielectricMACE 训练时，product.linear 的 irreps_in = interaction_irreps (dim=2048)
            → Linear weight shape = [40960]
          - 当前代码通过 SymmetricContractionWrapper.prod_irreps_out 初始化
            → irreps_in = 23x0e+51x1o+65x2e+65x3o (dim=956) → weight shape = [13632]
          - 两者不一致，load_state_dict 会报 size mismatch 并抛出 RuntimeError

        验证：
          interaction_irreps = 128x0e+128x1o+128x2e+128x3o
          Linear(interaction_irreps → hidden_irreps) weight:
            0e→0e: 128×128=16384, 1o→1o: 128×128=16384, 2e→2e: 128×64=8192
            Total = 40960 ✓
        """
        from wrapper_ops import Linear as WrapperLinear

        hidden_irreps = o3.Irreps("128x0e + 128x0o + 128x1e + 128x1o + 64x2e + 64x2o")
        # interaction_irreps = spherical_harmonics(L_max=3) × num_features
        #                    = (0e+1o+2e+3o) × 128 = 128x0e+128x1o+128x2e+128x3o
        sh_irreps = o3.Irreps.spherical_harmonics(3)
        num_features = hidden_irreps.count(o3.Irrep(0, 1))  # = 128
        interaction_irreps = (sh_irreps * num_features).sort()[0].simplify()

        model_dtype = next(self.model.parameters()).dtype

        for product in self.model.products:
            if product.linear.irreps_in.dim != interaction_irreps.dim:
                product.linear = WrapperLinear(
                    interaction_irreps,
                    hidden_irreps,
                    internal_weights=True,
                    shared_weights=True,
                    cueq_config=None,
                ).to(device=self.device, dtype=model_dtype)

    def predict(self, atoms):
        """
        预测给定 ASE Atoms 对象的介电张量 epsilon_inf
        返回: (3, 3) numpy array
        """
        data = ase_to_pyg_data(
            atoms, 
            num_elements=self.num_elements, 
            radial_cutoff=self.radial_cutoff, 
            device=self.device
        )
        # 将所有浮点 tensor 转换为模型 dtype
        # （worker 中 MACECalculator 会把 default_dtype 改为 float64，
        #  但 ase_to_pyg_data 输出 float32，两者必须统一）
        model_dtype = next(self.model.parameters()).dtype
        for attr in ['x', 'pos', 'positions', 'shifts', 'cell', 'node_attrs']:
            val = data.get(attr)
            if val is not None and isinstance(val, torch.Tensor) and val.is_floating_point():
                data[attr] = val.to(model_dtype)
        
        with torch.no_grad():
            output = self.model(data)
            pred_norm = output["dielectric_tensor"] # (1, 3, 3)
            
            # 使用 Scaler 反归一化
            # Scaler 期望输入也是 tensor
            pred_orig = self.scaler.inverse_transform(pred_norm)
            
            # 提取结果
            eps_inf = pred_orig.squeeze().cpu().numpy()
            
            # 显式清理 tensor
            del output, pred_norm, pred_orig, data

        return eps_inf

