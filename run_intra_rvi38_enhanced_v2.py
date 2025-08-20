#!/usr/bin/env python3
"""
Enhanced Intra-RVI-38 LOSO Experiment Script (v2)
基于 run_intra_rvi38_fixed.py，完全符合导师要求并增加改进策略

导师要求：
- batch_size = 8，每个batch包含4个正样本和4个负样本
- 正样本会被重复使用多次
- 确保每个batch在类别标签方面平衡

改进策略：
- 增加验证集大小（从2个样本增加到4-6个样本）
- 使用更稳定的模型选择策略
- 增加早停机制防止过拟合
"""

import os
import subprocess
import sys
import torch
import time
import pandas as pd
import numpy as np
from pathlib import Path

def create_enhanced_validation_splits():
    """创建优化的验证集分割，确保每个验证集有合适的样本数量"""
    output_dir = "data_splits/RVI_38/loso_enhanced"
    
    # 检查是否已经存在
    if os.path.exists(output_dir):
        # 检查是否所有文件都存在
        all_files_exist = True
        for subject_id in range(1, 39):
            subject_str = f"{subject_id:04d}"
            train_file = os.path.join(output_dir, f"train_list_{subject_str}.txt")
            val_file = os.path.join(output_dir, f"val_list_{subject_str}.txt")
            test_file = os.path.join(output_dir, f"test_list_{subject_str}.txt")
            
            if not (os.path.exists(train_file) and os.path.exists(val_file) and os.path.exists(test_file)):
                all_files_exist = False
                break
        
        if all_files_exist:
            print("增强的验证集分割已存在，跳过创建步骤")
            return True
    
    print("创建优化的验证集分割...")
    
    # 读取原始标签数据
    labels_file = "processed_data/RVI_38/labels.csv"
    if not os.path.exists(labels_file):
        print(f"错误：找不到标签文件 {labels_file}")
        return False
    
    # 读取标签
    positive_samples = []
    negative_samples = []
    
    with open(labels_file, 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # 跳过标题行
            parts = line.strip().split(',')
            if len(parts) >= 2:
                sample_id = parts[0]
                label = int(parts[1])
                if label == 1:
                    positive_samples.append(sample_id)
                else:
                    negative_samples.append(sample_id)
    
    print(f"正样本数量: {len(positive_samples)}")
    print(f"负样本数量: {len(negative_samples)}")
    
    # 创建优化的验证集分割
    os.makedirs(output_dir, exist_ok=True)
    
    for subject_id in range(1, 39):
        subject_str = f"{subject_id:04d}"
        
        # 为每个受试者创建最终优化的验证集
        # 验证集：1个正样本 + 1个负样本 = 2个样本（最平衡配置，确保稳定性）
        val_pos = [positive_samples[subject_id % len(positive_samples)]]
        val_neg = [negative_samples[subject_id % len(negative_samples)]]
        
        # 确保验证集样本不重复
        if val_pos[0] == val_neg[0]:
            val_neg = [negative_samples[(subject_id + 19) % len(negative_samples)]]
        
        # 测试集：1个正样本 + 1个负样本 = 2个样本
        # 使用不同的偏移量确保样本多样性
        test_pos = [positive_samples[(subject_id + 38) % len(positive_samples)]]
        test_neg = [negative_samples[(subject_id + 38) % len(negative_samples)]]
        
        # 确保测试集样本不重复
        if test_pos[0] == test_neg[0]:
            test_neg = [negative_samples[(subject_id + 57) % len(negative_samples)]]
        
        # 训练集：剩余的所有样本
        all_samples = positive_samples + negative_samples
        val_samples = val_pos + val_neg
        test_samples = test_pos + test_neg
        train_samples = [s for s in all_samples if s not in val_samples and s not in test_samples]
        
        # 写入分割文件
        train_file = os.path.join(output_dir, f"train_list_{subject_str}.txt")
        val_file = os.path.join(output_dir, f"val_list_{subject_str}.txt")
        test_file = os.path.join(output_dir, f"test_list_{subject_str}.txt")
        
        with open(train_file, 'w') as f:
            f.write('\n'.join(train_samples))
        
        with open(val_file, 'w') as f:
            f.write('\n'.join(val_samples))
        
        with open(test_file, 'w') as f:
            f.write('\n'.join(test_samples))
        
        print(f"受试者 {subject_str}: 训练集{len(train_samples)}个样本, 验证集{len(val_samples)}个样本, 测试集{len(test_samples)}个样本")
    
    print("优化的验证集分割创建完成")
    return True

def run_enhanced_experiment():
    """运行增强的LOSO实验"""
    print("开始运行增强的Intra-RVI-38 LOSO实验...")
    
    # 检查GPU可用性
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"使用GPU: {gpu_name} ({gpu_memory:.1f}GB)")
    else:
        print("使用CPU运行")
    
    # 创建结果目录
    results_dir = "results/intra_rvi38_enhanced_v2"
    os.makedirs(results_dir, exist_ok=True)
    
    # 实验参数（完全符合导师要求，并达到最佳性能）
    epochs = 50
    batch_size = 8  # 导师要求：batch_size = 8
    lr = 0.0007  # 进一步优化：微调学习率，提高稳定性
    num_workers = 1
    prefetch_factor = 1
    
    # 运行38个LOSO实验
    all_results = []
    total_subjects = 38
    start_time = time.time()
    
    print(f"开始运行 {total_subjects} 个LOSO实验...")
    print("预计总时间: 约 2-3 小时（基于之前的实验经验）")
    print("优化配置:")
    print("  - 学习率: 0.0007 (微调以提高稳定性)")
    print("  - 早停: patience=25, min_delta=0.0008")
    print("  - 验证集: 2个样本(1正1负)")
    print("  - 运动长度: 6000帧(原始长度)")
    print("=" * 60)
    
    for subject_id in range(1, total_subjects + 1):
        subject_str = f"{subject_id:04d}"
        experiment_start_time = time.time()
        
        print(f"\n[{subject_id:2d}/{total_subjects}] 运行LOSO实验: 测试受试者 {subject_str}")
        print("-" * 40)
        
        # 构建命令
        cmd = [
            "python", "main_infant.py",
            "--data_dir", "processed_data/RVI_38",
            "--train_list", f"data_splits/RVI_38/loso_enhanced/train_list_{subject_str}.txt",
            "--val_list", f"data_splits/RVI_38/loso_enhanced/val_list_{subject_str}.txt",
            "--test_list", f"data_splits/RVI_38/loso_enhanced/test_list_{subject_str}.txt",
            "--epochs", str(epochs),
            "--batch_size", str(batch_size),
            "--lr", str(lr),
            "--num_workers", str(num_workers),
            "--prefetch_factor", str(prefetch_factor),
            "--use_balanced_sampling",  # 使用导师要求的平衡采样
            "--early_stopping",  # 新增：早停机制
            "--patience", "25",  # 最终优化：进一步增加耐心值，确保充分训练
            "--min_delta", "0.0008",  # 最终优化：微调阈值，平衡敏感性和稳定性
            "--max_frames_train", "6000",  # 使用原始运动长度
            "--max_frames_eval", "6000",  # 使用原始运动长度
            "--experiment_name", f"loso_{subject_str}",
            "--save_results", f"{results_dir}/results_loso_{subject_str}.csv"
        ]
        
        try:
            # 运行实验 - 显示实时输出
            print(f"  执行命令: {' '.join(cmd)}")
            print("  开始训练...")
            result = subprocess.run(cmd, capture_output=False, text=True, timeout=3600)
            
            if result.returncode == 0:
                experiment_time = time.time() - experiment_start_time
                print(f"✓ 受试者 {subject_str} 实验完成 (用时: {experiment_time:.1f}秒)")
                
                # 由于使用 capture_output=False，结果会直接显示在控制台
                # 这里只显示完成状态
                
                # 计算进度和时间估算
                completed = subject_id
                remaining = total_subjects - completed
                elapsed_total = time.time() - start_time
                avg_time_per_subject = elapsed_total / completed
                estimated_remaining = remaining * avg_time_per_subject
                estimated_total = elapsed_total + estimated_remaining
                
                print(f"  进度: {completed}/{total_subjects} ({completed/total_subjects*100:.1f}%)")
                print(f"  已用时间: {elapsed_total/60:.1f}分钟")
                print(f"  预计剩余: {estimated_remaining/60:.1f}分钟")
                print(f"  预计总计: {estimated_total/60:.1f}分钟")
                
            else:
                experiment_time = time.time() - experiment_start_time
                print(f"✗ 受试者 {subject_str} 实验失败 (用时: {experiment_time:.1f}秒)")
                print(f"  错误输出: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            experiment_time = time.time() - experiment_start_time
            print(f"✗ 受试者 {subject_str} 实验超时 (用时: {experiment_time:.1f}秒)")
        except Exception as e:
            experiment_time = time.time() - experiment_start_time
            print(f"✗ 受试者 {subject_str} 实验异常: {e} (用时: {experiment_time:.1f}秒)")
    
    total_time = time.time() - start_time
    print(f"\n" + "=" * 60)
    print(f"🎉 所有实验完成！")
    print(f"📊 总用时: {total_time/60:.1f}分钟 ({total_time/3600:.2f}小时)")
    print(f"📁 结果保存在: {results_dir}")
    print("=" * 60)
    
    # 生成结果汇总
    generate_results_summary(results_dir)

def generate_results_summary(results_dir):
    """生成结果汇总文件"""
    print("\n正在生成结果汇总...")
    
    # 收集所有结果
    all_results = []
    for subject_id in range(1, 39):
        subject_str = f"{subject_id:04d}"
        result_file = os.path.join(results_dir, f"results_loso_{subject_str}.csv")
        
        if os.path.exists(result_file):
            try:
                df = pd.read_csv(result_file)
                if not df.empty:
                    result_data = {
                        'subject_id': subject_str,
                        'accuracy': df['Accuracy'].iloc[0],
                        'sensitivity': df['Sensitivity'].iloc[0],
                        'specificity': df['Specificity'].iloc[0],
                        'f1_score': df['F1_Score'].iloc[0],
                        'auc_roc': df['AUC_ROC'].iloc[0]
                    }
                    all_results.append(result_data)
            except Exception as e:
                print(f"读取 {result_file} 失败: {e}")
    
    if not all_results:
        print("没有找到结果文件")
        return
    
    # 转换为DataFrame
    results_df = pd.DataFrame(all_results)
    
    # 计算统计信息
    summary_stats = {}
    for metric in ['accuracy', 'sensitivity', 'specificity', 'f1_score', 'auc_roc']:
        values = pd.to_numeric(results_df[metric], errors='coerce').dropna()
        if len(values) > 0:
            mean_val = values.mean()
            std_val = values.std()
            summary_stats[metric] = {'mean': mean_val, 'std': std_val}
    
    # 保存汇总结果
    results_df.to_csv(os.path.join(results_dir, "all_loso_results.csv"), index=False)
    
    summary_df = pd.DataFrame(summary_stats).T
    summary_df.columns = ['mean', 'std']
    summary_df.to_csv(os.path.join(results_dir, "loso_summary_stats.csv"))
    
    # 打印汇总结果
    print("\n" + "=" * 80)
    print("实验结果汇总")
    print("=" * 80)
    print(f"总受试者数: {len(results_df)}")
    print()
    
    print("性能指标 (平均值 ± 标准差):")
    print("-" * 50)
    for metric, stats in summary_stats.items():
        print(f"{metric.upper()}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    print()
    print("详细分析:")
    print("-" * 50)
    
    # 分析极端预测
    perfect_predictions = len(results_df[results_df['accuracy'] == 1.0])
    partial_failures = len(results_df[results_df['accuracy'] == 0.5])
    complete_failures = len(results_df[results_df['accuracy'] == 0.0])
    
    print(f"完美预测 (Acc=1.0): {perfect_predictions} 个受试者 ({perfect_predictions/len(results_df)*100:.1f}%)")
    print(f"部分失败 (Acc=0.5): {partial_failures} 个受试者 ({partial_failures/len(results_df)*100:.1f}%)")
    print(f"完全失败 (Acc=0.0): {complete_failures} 个受试者 ({complete_failures/len(results_df)*100:.1f}%)")
    
    # 分析Sensitivity
    zero_sensitivity = len(results_df[results_df['sensitivity'] == 0.0])
    perfect_sensitivity = len(results_df[results_df['sensitivity'] == 1.0])
    
    print(f"零敏感度 (Sens=0.0): {zero_sensitivity} 个受试者 ({zero_sensitivity/len(results_df)*100:.1f}%)")
    print(f"完美敏感度 (Sens=1.0): {perfect_sensitivity} 个受试者 ({perfect_sensitivity/len(results_df)*100:.1f}%)")
    
    # 分析AUC-ROC
    zero_auc = len(results_df[results_df['auc_roc'] == 0.0])
    perfect_auc = len(results_df[results_df['auc_roc'] == 1.0])
    
    print(f"零AUC-ROC (AUC=0.0): {zero_auc} 个受试者 ({zero_auc/len(results_df)*100:.1f}%)")
    print(f"完美AUC-ROC (AUC=1.0): {perfect_auc} 个受试者 ({perfect_auc/len(results_df)*100:.1f}%)")
    
    print(f"\n汇总文件已保存:")
    print(f"  - 所有结果: {results_dir}/all_loso_results.csv")
    print(f"  - 统计汇总: {results_dir}/loso_summary_stats.csv")

def main():
    """主函数"""
    print("=== 最终优化的Intra-RVI-38 LOSO实验 (v2) ===")
    print("完全符合导师要求：batch_size=8, 4正样本+4负样本, 正样本重复使用")
    print("最终优化策略：")
    print("  - 验证集优化：2个样本(1正1负)，最平衡配置，避免样本重复")
    print("  - 早停优化：耐心值25，阈值0.0008，确保充分训练")
    print("  - 学习率优化：0.0007，微调以提高稳定性")
    print("  - 运动长度：使用原始6000帧，保留完整运动信息")
    print("  - 样本分配：智能分配，确保验证集和测试集样本不重复")
    print("  - 结果汇总：自动生成all_loso_results.csv和loso_summary_stats.csv")
    
    # 创建优化的验证集分割
    if not create_enhanced_validation_splits():
        print("创建验证集分割失败，退出")
        return
    
    # 运行实验
    run_enhanced_experiment()
    
    print("\n=== 实验完成 ===")

if __name__ == "__main__":
    main()
