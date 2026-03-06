import os
import torch
import numpy as np
import csv
from ase.io import read
from ase.optimize import FIRE
from mace.calculators import MACECalculator
from mace.data import AtomicData
from mace.tools import torch_geometric
from mace.data.utils import config_from_atoms
from multiprocessing import Process, Queue, set_start_method
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None
    
import warnings
from pathlib import Path

# Suppress TorchScript UserWarning
warnings.filterwarnings("ignore", message=".*The TorchScript type system doesn't support instance-level annotations on empty non-base types.*")

# 导入介电常数预测器
from dielectric_predictor import DielectricPredictor

# ========= 性能与断点配置区 =========
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "/home/liaohui/桌面/MACE-LES-MP_2025.12.28/MACELES-MPtrj-A800-Final.model"
DIELECTRIC_MODEL_DIR = "/home/liaohui/桌面/piezomace-v1/results_dielectric_mace_v3"
INPUT_DIR = "/home/liaohui/桌面/GNoME_predicted_data"
# 确保输出文件路径相对于脚本所在目录
OUTPUT_TXT = os.path.join(SCRIPT_DIR, "gnome_piezo_e33_screening_with_dielectric.txt")

RELAX_ION = True                    # [回归原始方案] True: 允许原子弛豫 (Relaxed-ion), 保持高精度方案
NUM_WORKERS = 24                    # 显存占用不足50%，提升至24进程 (每卡12个)，提高GPU利用率
STRAIN = 0.01                       # ±1% 中心差分
FMAX = 0.01                         # 弛豫收敛阈值
# ===================================

# 兼容性补丁
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

def get_polarization_z(atoms, calc, eps_inf, device):
    """提取 Pz 分量，使用 LES 理论修正：P = P_les * sqrt(eps_zz)
    
    Args:
        eps_inf: (3, 3) 介电张量
    """
    model = calc.models[0]
    z_table = calc.z_table
    r_max = calc.r_max
    
    config = config_from_atoms(atoms)
    data = AtomicData.from_config(config, z_table=z_table, cutoff=r_max)
    data_loader = torch_geometric.dataloader.DataLoader(dataset=[data], batch_size=1)
    batch = next(iter(data_loader)).to(device)
    
    output = model(batch.to_dict())
    
    # 及时清理不必要的数据引用
    q_les = None
    if "latent_charges" in output:
        # 直接拿出来转成 numpy，不保留 Tensor 引用，防止计算图不释放
        q_les = output["latent_charges"].detach().cpu().numpy().reshape(-1)
    
    # 手动释放显存/Tensor
    del output, batch, data, config, data_loader
    
    if q_les is None:
        return 0.0

    # 1. 获取潜电荷 (已转为 numpy)
    # q_les = ...
    
    vol = atoms.get_volume()
    pos = atoms.get_positions()
    center = np.mean(pos, axis=0)
    pos_centered = pos - center

    # 2. 计算潜电偶极矩 (Latent Dipole)
    dipole_les = np.sum(pos_centered * q_les[:, None], axis=0) # [Px, Py, Pz]_les
    
    # 3. MACE-LES 物理修正: P_phys = sqrt(epsilon_inf) * P_les
    # 注意：对于各向异性介质，这涉及到张量运算。
    # 简化处理：由于我们主要关注 z 方向极化 Pz，且通常近似认为 epsilon 近似对角化或主要分量在对角线上
    # 取 eps_zz 的平方根进行缩放。更严谨的做法是 sqrtM(eps) @ dipole_les，但这里只算 Pz。
    
    eps_zz = eps_inf[2, 2]
    # 确保 eps_zz 为正，物理上必须 > 1
    if eps_zz < 1.0: eps_zz = 1.0 
    
    scale_factor = np.sqrt(eps_zz)
    dipole_z_phys = dipole_les[2] * scale_factor
    
    # 转换为 C/m^2
    CONV = 16.0217663
    Pz = (dipole_z_phys / vol) * CONV
    
    del q_les, dipole_les    # 删除大数组引用
    
    return float(Pz)

def apply_z_strain(atoms, eps_z):
    """仅施加 z 方向应变 epsilon_zz"""
    atoms_strained = atoms.copy()
    cell = atoms_strained.get_cell()
    
    # 构建形变梯度矩阵 F = I + epsilon
    F = np.eye(3)
    F[2, 2] += eps_z
    
    new_cell = cell @ F.T
    atoms_strained.set_cell(new_cell, scale_atoms=False)
    
    pos = atoms_strained.get_positions()
    new_pos = pos @ F.T
    atoms_strained.set_positions(new_pos)
    return atoms_strained

def worker_task(file_list, output_queue, device):
    """每个进程独立任务循环"""
    import gc # 确保 gc 导入
    try:
        calc = MACECalculator(model_paths=MODEL_PATH, device=device, default_dtype="float64")
    except Exception as e:
        output_queue.put(f"ERROR INIT on {device}: {str(e)}")
        return
    
    # 初始化介电常数预测器 (每个进程一份)
    try:
        dielectric_predictor = DielectricPredictor(DIELECTRIC_MODEL_DIR, device=device)
    except Exception as e:
        output_queue.put(f"ERROR INIT DIELECTRIC on {device}: {str(e)}")
        return

    for filename in file_list:
        try:
            # 手动执行垃圾回收，确保上一轮循环的内存被释放
            gc.collect() 
            if torch.cuda.is_available():
                torch.cuda.empty_cache() # 释放未使用的显存碎片
                
            filepath = os.path.join(INPUT_DIR, filename)
            atoms = read(filepath)
            atoms.calc = calc

            # 跳过含锕系/超重元素（原子序数 ≥ 89）的结构
            # DielectricMACE 的 num_elements=89，这些元素 one-hot 编码会越界
            from ase.data import atomic_numbers as _anum
            max_Z = max(_anum[s] for s in atoms.get_chemical_symbols())
            if max_Z >= 89:
                output_queue.put(f"SKIP {filename}: contains element with Z={max_Z} (>= 89, not supported by DielectricMACE)")
                continue
            
            # 1. 基态处理
            # 缩减 fmax 和 steps 限制，避免死循环消耗
            if RELAX_ION:
                FIRE(atoms, logfile=None).run(fmax=FMAX, steps=200)
            
            formula = atoms.get_chemical_formula()

            # 预测高频介电常数 (基态)
            eps_inf = dielectric_predictor.predict(atoms)
            # 在某些情况下 eps 可能非正定，做一下简单的截断保护
            if eps_inf[2,2] < 1.0: eps_inf[2,2] = 1.0
            
            # 2. 计算 e33
            # +eps_z
            atoms_plus = apply_z_strain(atoms, STRAIN)
            atoms_plus.calc = calc
            if RELAX_ION:
                FIRE(atoms_plus, logfile=None).run(fmax=FMAX, steps=100)
            # 假定小应变下 eps_inf 变化不大，仍使用基态的 eps_inf
            pz_plus = get_polarization_z(atoms_plus, calc, eps_inf, device)
            
            # 释放 atoms_plus 对象
            atoms_plus.calc = None # 防止循环引用
            del atoms_plus
            
            # -eps_z
            atoms_minus = apply_z_strain(atoms, -STRAIN)
            atoms_minus.calc = calc
            if RELAX_ION:
                FIRE(atoms_minus, logfile=None).run(fmax=FMAX, steps=100)
            pz_minus = get_polarization_z(atoms_minus, calc, eps_inf, device)
            
            # 释放 atoms_minus 对象
            atoms_minus.calc = None
            del atoms_minus
            
            e33 = (pz_plus - pz_minus) / (2 * STRAIN)
            
            # 格式化输出
            result_line = f"{filename:<40} {formula:<20} {e33:12.6f} {eps_inf[2,2]:8.3f}"
            output_queue.put(result_line)
            
            # 清理本轮循环剩余对象（atoms_plus/minus 已在上面提前释放）
            del atoms, pz_plus, pz_minus, e33, eps_inf
            
        except Exception as e:
            output_queue.put(f"ERROR {filename}: {str(e)}")



def main():
    # 1. 获取所有 CIF 文件 (递归扫描子文件夹，支持 .cif 和 .CIF)
    print(f"🔍 正在扫描文件夹 (包含子目录): {INPUT_DIR}")
    all_files_full = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith('.cif'):
                # 统一使用正斜杠并规范化路径，避免 Windows/Linux 匹配差异
                rel_path = os.path.relpath(os.path.join(root, f), INPUT_DIR).replace('\\', '/')
                all_files_full.append(rel_path)
    
    num_total = len(all_files_full)
    
    done_files = set()
    if os.path.exists(OUTPUT_TXT):
        print(f"📖 正在读取已有结果文件: {OUTPUT_TXT}")
        with open(OUTPUT_TXT, "r") as f:
            for line in f:
                parts = line.split()
                if parts and (parts[0].lower().endswith('.cif')):
                    # 同样规范化已有结果中的路径
                    done_files.add(parts[0].replace('\\', '/'))
        print(f"✅ 已记录完成任务: {len(done_files)} 个")
    
    todo_files = [f for f in all_files_full if f not in done_files]
    num_todo = len(todo_files)
    
    if num_todo == 0:
        print("🎉 所有任务已完成！")
        return

    # 检测可用 GPU 数量
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("⚠️ 未检测到 GPU，将使用 CPU 进行计算。")
        devices = ["cpu"] * NUM_WORKERS
    else:
        devices = [f"cuda:{i % num_gpus}" for i in range(NUM_WORKERS)]

    print(f"🚀 [针对 RTX 3090 x{num_gpus} 优化] 启动 {NUM_WORKERS} 进程 | RelaxIon={RELAX_ION}")
    print(f"📊 进度概览: 已完成 {len(done_files)} | 剩余 {num_todo} | 总数 {num_total}")

    # 2. 任务分片
    # 随机打乱任务顺序，避免复杂任务扎堆
    import random
    random.shuffle(todo_files)

    chunks = np.array_split(todo_files, NUM_WORKERS)
    output_queue = Queue()
    processes = []
    
    for i in range(NUM_WORKERS):
        if len(chunks[i]) == 0: continue
        p = Process(target=worker_task, args=(chunks[i].tolist(), output_queue, devices[i]))
        p.start()
        processes.append(p)

    # 3. 结果写入
    header = f"{'filename':<40} {'formula':<20} {'e33':>12} {'eps_zz':>8}"
    file_mode = "a" if os.path.exists(OUTPUT_TXT) else "w"
    
    with open(OUTPUT_TXT, file_mode) as f:
        if file_mode == "w":
            f.write(header + "\n")
        
        # 优化进度条显示：显示总进度(即包含已完成的部分)
        pbar = tqdm(total=num_total, initial=len(done_files), desc="GNoME e33 Screening") if tqdm else None
        count = 0
        while count < num_todo:
            res = output_queue.get()
            if res.startswith("ERROR"):
                print(f"\n{res}")
            elif res.startswith("SKIP"):
                print(f"\n{res}")  # 打印跳过信息，不写入结果文件
            else:
                f.write(res + "\n")
                f.flush()
            
            if pbar: pbar.update(1)
            count += 1
            
        if pbar: pbar.close()

    for p in processes: p.join()
    print(f"\n✅ 计算完成，结果保存至: {OUTPUT_TXT}")

if __name__ == "__main__":
    try:
        set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
