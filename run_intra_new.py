#!/usr/bin/env python3
"""
Intra-New 实验脚本
域内新数据集性能测试（9-fold，9个模型）

按导师要求对齐对方项目（Deep learning empowered sensor fusion boosts infant movement classification）的9折方案：
- 使用其提供的 sample_list 与 random_indices 复现训练/测试划分与训练重排；
- 训练集经 random_indices 重排后，最后 1/8 用作验证集；
- 我们直接使用本仓库的 FeederInfant 读取 processed_data/New_Public_Dataset 下的样本，并依据外部列表生成的文件名列表进行训练与评估；
- 共训练 9 个模型（每折一个）。
"""

import os
import time
import sys
import numpy as np
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from model.HDGCN import Model
from graph.infant_hierarchy import InfantSkeleton
from feeders.feeder_infant import FeederInfant


def custom_collate_fn(batch):
    """
    自定义collate函数，将numpy数组转换为tensor并确保数据类型为float32
    """
    data_list = []
    label_list = []
    
    for data, label in batch:
        # 确保数据为float32类型
        if isinstance(data, np.ndarray):
            data = data.astype(np.float32)
        data_list.append(torch.from_numpy(data))
        # 确保标签是标量
        if isinstance(label, np.ndarray):
            label = label.item()
        label_list.append(int(label))
    
    # 堆叠数据
    batch_data = torch.stack(data_list, dim=0)
    batch_labels = torch.tensor(label_list, dtype=torch.long)
    
    return batch_data, batch_labels


PROCESSED_DIR = os.path.join("processed_data", "New_Public_Dataset")
SPLITS_INPUT_DIR = os.path.join("data_splits", "New_Public_Dataset", "9fold")
SPLITS_INTERNAL_DIR = os.path.join("data_splits", "New_Public_Dataset", "9fold_internal")
SPLITS_SUBJECT_STRICT_DIR = os.path.join("data_splits", "New_Public_Dataset", "9fold_subject_strict")

def generate_internal_9fold_lists(seed: int = 42):
    """
    基于本项目已有的新数据集与9折划分，按导师要求进行：
    - 从 SPLITS_INPUT_DIR 读取每折 train/test 文件名列表（本项目数据集）；
    - 生成随机重排索引（保存为记录），按索引重排训练列表；
    - 取重排后训练列表的最后 1/8 作为验证集；
    - 输出 train/val/test 列表到 SPLITS_INTERNAL_DIR。
    """
    os.makedirs(SPLITS_INTERNAL_DIR, exist_ok=True)

    rng = np.random.RandomState(seed)

    for fold in range(1, 10):
        train_src = os.path.join(SPLITS_INPUT_DIR, f"train_list_fold_{fold}.txt")
        test_src = os.path.join(SPLITS_INPUT_DIR, f"test_list_fold_{fold}.txt")
        if not os.path.exists(train_src) or not os.path.exists(test_src):
            raise FileNotFoundError(f"缺少内部样本列表：{train_src} 或 {test_src}")

        # 读取文件名
        with open(train_src, 'r', encoding='utf-8') as f:
            train_files = [line.strip() for line in f if line.strip()]
        with open(test_src, 'r', encoding='utf-8') as f:
            test_files = [line.strip() for line in f if line.strip()]

        # 生成并保存随机索引（对训练集行索引）
        idx_list = rng.permutation(len(train_files)).tolist()
        rand_out = os.path.join(SPLITS_INTERNAL_DIR, f"random_indices_train_fold_{fold}.txt")
        with open(rand_out, 'w', encoding='utf-8') as fw:
            for i in idx_list:
                fw.write(str(i) + "\n")

        # 应用重排
        reordered_train = [train_files[i] for i in idx_list]

        # 划分验证集：最后 1/8
        val_size = max(1, len(reordered_train) // 8)
        val_files = reordered_train[-val_size:]
        train_files_final = reordered_train[:-val_size]

        # 写出列表文件
        def write_list(path, items):
            with open(path, 'w', encoding='utf-8') as fw:
                for it in items:
                    fw.write(it + "\n")

        write_list(os.path.join(SPLITS_INTERNAL_DIR, f"train_list_fold_{fold}.txt"), train_files_final)
        write_list(os.path.join(SPLITS_INTERNAL_DIR, f"val_list_fold_{fold}.txt"), val_files)
        write_list(os.path.join(SPLITS_INTERNAL_DIR, f"test_list_fold_{fold}.txt"), test_files)

    print(f"已基于本项目数据生成9折列表至: {SPLITS_INTERNAL_DIR}")

def run_original_format_experiment(fold):
    """运行每折训练/评估（使用对方9折与随机索引逻辑生成的列表，直接以FeederInfant加载）。"""
    
    print(f"\n==== 开始实验: Intra-New Dataset Fold {fold} ====")
    
    # 检查结果文件是否已存在
    result_file = f"results/intra_new/results_fold_{fold}.csv"
    if os.path.exists(result_file):
        print(f"Fold {fold} 结果已存在，跳过")
        return True
    
    # 设置CUDA设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}", flush=True)
    
    # 构造数据集列表路径（subject严格互斥+去重版本，如不存在则回落到internal）
    splits_dir = SPLITS_SUBJECT_STRICT_DIR if os.path.exists(SPLITS_SUBJECT_STRICT_DIR) and os.listdir(SPLITS_SUBJECT_STRICT_DIR) else SPLITS_INTERNAL_DIR
    train_list = os.path.join(splits_dir, f"train_list_fold_{fold}.txt")
    val_list = os.path.join(splits_dir, f"val_list_fold_{fold}.txt")
    test_list = os.path.join(splits_dir, f"test_list_fold_{fold}.txt")

    # 创建数据集与加载器（训练集启用增强）
    train_dataset = FeederInfant(PROCESSED_DIR, train_list=train_list, train=True, max_frames=250)
    val_dataset = FeederInfant(PROCESSED_DIR, test_list=val_list, max_frames=250)  # 对齐外部项目设置
    test_dataset = FeederInfant(PROCESSED_DIR, test_list=test_list, max_frames=250)  # 对齐外部项目设置

    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    print(f"Test set: {len(test_dataset)} samples")

    # 创建数据加载器 - 进一步减少batch_size以节省GPU内存
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=False, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False, collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False, collate_fn=custom_collate_fn)
    
    # 创建HD-GCN模型
    model = Model(
        num_class=2,
        num_point=17,
        num_person=1,
        graph='graph.infant_hierarchy.InfantSkeleton',
        graph_args={},
        in_channels=2
    )
    
    # 将模型移动到设备
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("Starting HD-GCN model training...", flush=True)
    best_val_acc = 0
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    for epoch in range(20):
        model.train()
        train_loss = 0.0
        start_time = time.time()
        with tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/20", ncols=100, leave=True) as tbar:
            for batch_idx, (batch_x, batch_y) in tbar:
                # 确保数据在正确的设备上
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
    
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
    
                tbar.set_postfix(loss=(train_loss / (batch_idx + 1)))
    
        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                # 确保数据在正确的设备上
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                
                outputs = model(batch_x)
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
    
        val_acc = val_correct / val_total if val_total > 0 else 0.0
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/20, Train Loss: {train_loss/len(train_loader):.4f}, Val Acc: {val_acc:.4f}, 用时: {elapsed:.1f}s", flush=True)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'results/intra_new/best_model_fold_{fold}.pth')
        
        # 每个epoch结束后清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 测试
    model.load_state_dict(torch.load(f'results/intra_new/best_model_fold_{fold}.pth', map_location=device))
    model.eval()
    test_correct = 0
    test_total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            # 确保数据在正确的设备上
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    test_acc = test_correct / test_total if test_total > 0 else 0.0
    print(f"Fold {fold} test accuracy: {test_acc:.4f}")
    
    # 保存结果
    import pandas as pd
    from sklearn.metrics import f1_score, confusion_matrix
    cm = confusion_matrix(all_labels, all_predictions)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    results = {
        'fold': fold,
        'accuracy': test_acc,
        'f1_score': f1_score(all_labels, all_predictions),
        'sensitivity': sensitivity,
        'specificity': specificity
    }
    
    os.makedirs('results/intra_new', exist_ok=True)
    pd.DataFrame([results]).to_csv(f'results/intra_new/results_fold_{fold}.csv', index=False)
    print(f"Results saved to: results/intra_new/results_fold_{fold}.csv")
    
    return True
    # NOTE: 删除了旧的子脚本生成与执行代码块（已改为内联实现）

def run_intra_new_experiment():
    """运行Intra-New实验（9-fold，9个模型）"""
    print("\n" + "="*80)
    print("开始Intra-New实验（9-fold，9个模型）")
    print("="*80)
    
    # 创建结果目录
    os.makedirs("results/intra_new", exist_ok=True)

    # 优先生成subject严格互斥+去重的9折列表（一次性）
    if not os.path.exists(SPLITS_SUBJECT_STRICT_DIR) or not os.path.exists(os.path.join(SPLITS_SUBJECT_STRICT_DIR, "train_list_fold_1.txt")):
        os.system("python utils/generate_subject_strict_splits.py")
    # 兜底：若严格互斥列表不存在，则生成internal（仅随机重排+1/8验证）
    if not os.path.exists(SPLITS_SUBJECT_STRICT_DIR) or not os.listdir(SPLITS_SUBJECT_STRICT_DIR):
        generate_internal_9fold_lists()
    
    # 运行9个fold的实验（单进程内联执行）
    success_count = 0
    for fold in range(1, 10):
        success = run_original_format_experiment(fold)
        if success:
            success_count += 1
    
    print(f"\n实验完成！成功运行 {success_count}/9 个fold")
    
    # 汇总结果
    if success_count > 0:
        print("\n汇总结果:")
        import pandas as pd
        all_results = []
        for fold in range(1, 10):
            result_file = f"results/intra_new/results_fold_{fold}.csv"
            if os.path.exists(result_file):
                try:
                    df = pd.read_csv(result_file)
                    all_results.append(df)
                except Exception as e:
                    print(f"读取结果文件失败: {e}")
        
        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            mean_results = combined_results.mean(numeric_only=True)
            print(f"平均准确率: {mean_results['accuracy']:.4f}")
            print(f"平均F1分数: {mean_results['f1_score']:.4f}")
            print(f"平均灵敏度: {mean_results['sensitivity']:.4f}")
            print(f"平均特异性: {mean_results['specificity']:.4f}")
            
            # 保存汇总结果
            combined_results.to_csv("results/intra_new/all_results.csv", index=False)
            print("汇总结果已保存到: results/intra_new/all_results.csv")
    
    return success_count == 9

def generate_summary_report():
    """生成Intra-New汇总报告"""
    print("\n" + "="*80)
    print("生成Intra-New实验汇总报告")
    print("="*80)
    
    import pandas as pd
    import glob
    
    # 收集Intra-New结果
    new_files = glob.glob("results/intra_new/*.csv")
    if new_files:
        all_results = []
        for file in new_files:
            df = pd.read_csv(file)
            df['experiment_type'] = 'Intra-New'
            all_results.append(df)
        
        combined_results = pd.concat(all_results, ignore_index=True)
        
        # 计算平均值
        summary = combined_results.agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
            'sensitivity': ['mean', 'std'],
            'specificity': ['mean', 'std']
        }).round(4)
        
        print("\nIntra-New实验结果汇总:")
        print(summary)
        
        # 保存汇总结果
        combined_results.to_csv("results/intra_new_summary.csv", index=False)
        summary.to_csv("results/intra_new_summary_stats.csv")
        
        print(f"\n汇总报告已保存:")
        print(f"  - 详细结果: results/intra_new_summary.csv")
        print(f"  - 统计汇总: results/intra_new_summary_stats.csv")
    else:
        print("未找到Intra-New实验结果文件")

def main():
    """主函数"""
    print("Intra-New 实验脚本")
    print("="*80)
    print("实验类型: 域内新数据集性能测试（9-fold，9个模型）")
    print("严格按照原实验格式")
    print("="*80)
    
    # 运行实验
    success = run_intra_new_experiment()
    
    # 生成汇总报告
    generate_summary_report()
    
    # 输出最终结果
    print("\n" + "="*80)
    print("Intra-New实验完成！")
    print("="*80)
    status = "成功" if success else "失败"
    print(f"实验状态: {status}")

if __name__ == "__main__":
    main() 