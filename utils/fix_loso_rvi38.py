#!/usr/bin/env python3
"""
修复RVI-38 LOSO实验
根据导师要求：
1. 每个受试者轮流作为测试集，总共38个模型
2. 每个训练集随机选择1个正样本和1个负样本作为验证集
3. 处理严重的类别不平衡问题
"""

import os
import json
import random
import numpy as np
import pandas as pd
from collections import defaultdict

def load_rvi38_labels():
    """加载RVI-38标签信息"""
    labels_file = "processed_data/RVI_38/labels_with_subject.csv"
    df = pd.read_csv(labels_file)
    
    # 按受试者分组
    subject_samples = defaultdict(list)
    for _, row in df.iterrows():
        subject_id = row['subject_id']
        filename = row['filename']
        label = row['label']
        subject_samples[subject_id].append({
            'filename': filename,
            'label': label,
            'subject_id': subject_id
        })
    
    return subject_samples

def generate_fixed_loso_splits():
    """生成修复的LOSO分割"""
    print("生成修复的RVI-38 LOSO分割...")
    
    subject_samples = load_rvi38_labels()
    all_subjects = sorted(subject_samples.keys())
    
    # 设置随机种子确保可重复性
    random.seed(42)
    np.random.seed(42)
    
    loso_splits = {}
    val_selection = {}
    
    for test_subject in all_subjects:
        print(f"处理测试受试者: {test_subject}")
        
        # 训练集：除了测试受试者外的所有受试者
        train_subjects = [s for s in all_subjects if s != test_subject]
        
        # 收集训练样本
        train_samples = []
        for subject in train_subjects:
            train_samples.extend(subject_samples[subject])
        
        # 按标签分组
        train_pos_samples = [s for s in train_samples if s['label'] == 1]
        train_neg_samples = [s for s in train_samples if s['label'] == 0]
        
        print(f"  训练集: {len(train_pos_samples)}个正样本, {len(train_neg_samples)}个负样本")
        
        # 随机选择验证集：1个正样本 + 1个负样本
        if len(train_pos_samples) > 0 and len(train_neg_samples) > 0:
            val_pos_sample = random.choice(train_pos_samples)
            val_neg_sample = random.choice(train_neg_samples)
            
            # 从训练集中移除验证样本
            train_samples = [s for s in train_samples 
                           if s['filename'] != val_pos_sample['filename'] 
                           and s['filename'] != val_neg_sample['filename']]
            
            val_samples = [val_pos_sample, val_neg_sample]
        else:
            print(f"  警告: 受试者{test_subject}的训练集类别不平衡，跳过")
            continue
        
        # 测试集：测试受试者的所有样本
        test_samples = subject_samples[test_subject]
        
        # 保存分割信息
        split_key = f"split_{test_subject}"
        loso_splits[split_key] = {
            'train': [s['filename'] for s in train_samples],
            'val': [s['filename'] for s in val_samples],
            'test': [s['filename'] for s in test_samples]
        }
        
        val_selection[split_key] = {
            'val_pos_subject': val_pos_sample['subject_id'],
            'val_neg_subject': val_neg_sample['subject_id']
        }
        
        print(f"  训练集: {len(train_samples)}个样本")
        print(f"  验证集: {len(val_samples)}个样本")
        print(f"  测试集: {len(test_samples)}个样本")
    
    # 保存分割文件
    loso_dir = "data_splits/RVI_38/loso_fixed"
    os.makedirs(loso_dir, exist_ok=True)
    
    # 保存验证集选择
    with open(os.path.join(loso_dir, "val_selection.json"), 'w') as f:
        json.dump(val_selection, f, indent=2)
    
    # 保存每个分割的文件列表
    for split_key, split_data in loso_splits.items():
        subject_id = split_key.split('_')[1]
        
        # 训练集
        with open(os.path.join(loso_dir, f"train_list_{subject_id}.txt"), 'w') as f:
            for filename in split_data['train']:
                f.write(f"{filename}\n")
        
        # 验证集
        with open(os.path.join(loso_dir, f"val_list_{subject_id}.txt"), 'w') as f:
            for filename in split_data['val']:
                f.write(f"{filename}\n")
        
        # 测试集
        with open(os.path.join(loso_dir, f"test_list_{subject_id}.txt"), 'w') as f:
            for filename in split_data['test']:
                f.write(f"{filename}\n")
    
    print(f"LOSO分割已保存到: {loso_dir}")
    return loso_splits

def analyze_class_balance():
    """分析类别平衡情况"""
    print("\n分析RVI-38类别平衡情况...")
    
    subject_samples = load_rvi38_labels()
    all_subjects = sorted(subject_samples.keys())
    
    total_pos = 0
    total_neg = 0
    
    for subject_id in all_subjects:
        samples = subject_samples[subject_id]
        pos_count = sum(1 for s in samples if s['label'] == 1)
        neg_count = sum(1 for s in samples if s['label'] == 0)
        total_pos += pos_count
        total_neg += neg_count
        
        print(f"受试者{subject_id}: {pos_count}个正样本, {neg_count}个负样本")
    
    print(f"\n总计: {total_pos}个正样本, {total_neg}个负样本")
    print(f"正样本比例: {total_pos/(total_pos+total_neg)*100:.1f}%")
    
    # 分析LOSO后的训练集平衡情况
    print("\n分析LOSO后的训练集平衡情况...")
    
    for test_subject in all_subjects[:5]:  # 只分析前5个作为示例
        train_subjects = [s for s in all_subjects if s != test_subject]
        train_samples = []
        for subject in train_subjects:
            train_samples.extend(subject_samples[subject])
        
        train_pos = sum(1 for s in train_samples if s['label'] == 1)
        train_neg = sum(1 for s in train_samples if s['label'] == 0)
        
        print(f"测试受试者{test_subject}的训练集: {train_pos}个正样本, {train_neg}个负样本")

def create_balanced_training_script():
    """创建处理类别不平衡的训练脚本"""
    script_content = '''#!/usr/bin/env python3
"""
修复的RVI-38 LOSO实验脚本
处理类别不平衡问题
"""

import subprocess
import os
import time
import sys
import pandas as pd
import numpy as np

def run_fixed_loso_experiment():
    """运行修复的LOSO实验"""
    print("\\n" + "="*80)
    print("开始修复的RVI-38 LOSO实验")
    print("处理类别不平衡问题")
    print("="*80)
    
    # 创建结果目录
    os.makedirs("results/intra_rvi38_fixed", exist_ok=True)
    
    success_count = 0
    all_results = []
    
    for i in range(1, 39):
        subject_id = f"{i:04d}"
        print(f"\\n运行LOSO实验 {i}/38: 测试受试者 {subject_id}")
        
        cmd = [
            "python", "main_infant.py",
            "--data_dir", "processed_data/RVI_38/",
            "--train_list", f"data_splits/RVI_38/loso_fixed/train_list_{subject_id}.txt",
            "--val_list", f"data_splits/RVI_38/loso_fixed/val_list_{subject_id}.txt",
            "--test_list", f"data_splits/RVI_38/loso_fixed/test_list_{subject_id}.txt",
            "--epochs", "20",
            "--batch_size", "8",
            "--lr", "0.001",
            "--num_workers", "4",
            "--prefetch_factor", "2",
            "--max_frames_train", "6000",
            "--max_frames_eval", "6000",
            "--micro_batch_size", "1",
            "--grad_accum_steps", "8",
            # 添加类别平衡处理
            "--use_weighted_loss",  # 使用加权损失
            "--experiment_name", f"intra_rvi38_loso_fixed_{subject_id}",
            "--save_results", f"results/intra_rvi38_fixed/results_loso_{subject_id}.csv",
            "--monitor_gpu"
        ]
        
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=False)
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"LOSO {subject_id} 完成，用时: {elapsed/60:.1f}分钟")
            success_count += 1
            
            # 读取并收集结果
            result_file = f"results/intra_rvi38_fixed/results_loso_{subject_id}.csv"
            if os.path.exists(result_file):
                try:
                    df = pd.read_csv(result_file)
                    if not df.empty:
                        result_data = {
                            'subject_id': subject_id,
                            'accuracy': df['Accuracy'].iloc[0] if 'Accuracy' in df.columns else np.nan,
                            'sensitivity': df['Sensitivity'].iloc[0] if 'Sensitivity' in df.columns else np.nan,
                            'specificity': df['Specificity'].iloc[0] if 'Specificity' in df.columns else np.nan,
                            'f1_score': df['F1_Score'].iloc[0] if 'F1_Score' in df.columns else np.nan,
                            'auc_roc': df['AUC_ROC'].iloc[0] if 'AUC_ROC' in df.columns else np.nan
                        }
                        all_results.append(result_data)
                        print(f"  结果: Acc={result_data['accuracy']:.4f}, F1={result_data['f1_score']:.4f}")
                except Exception as e:
                    print(f"  读取结果文件失败: {e}")
        else:
            print(f"LOSO {subject_id} 失败")
    
    print(f"\\n修复的LOSO实验完成！成功运行 {success_count}/38 个模型")
    
    # 计算统计结果
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        summary_stats = {}
        for metric in ['accuracy', 'sensitivity', 'specificity', 'f1_score', 'auc_roc']:
            if metric in results_df.columns:
                values = pd.to_numeric(results_df[metric], errors='coerce').dropna()
                if len(values) > 0:
                    mean_val = values.mean()
                    std_val = values.std()
                    summary_stats[metric] = {'mean': mean_val, 'std': std_val}
        
        # 保存结果
        results_df.to_csv("results/intra_rvi38_fixed/all_loso_results.csv", index=False)
        
        summary_df = pd.DataFrame(summary_stats).T
        summary_df.columns = ['mean', 'std']
        summary_df.to_csv("results/intra_rvi38_fixed/loso_summary_stats.csv")
        
        # 打印汇总结果
        print("\\n" + "="*80)
        print("修复的LOSO实验结果汇总（平均值±标准差）:")
        print("="*80)
        for metric, stats in summary_stats.items():
            print(f"{metric.upper()}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    return success_count == 38

if __name__ == "__main__":
    run_fixed_loso_experiment()
'''
    
    with open("run_intra_rvi38_fixed.py", 'w') as f:
        f.write(script_content)
    
    print("修复的训练脚本已创建: run_intra_rvi38_fixed.py")

def main():
    """主函数"""
    print("修复RVI-38 LOSO实验")
    print("="*80)
    
    # 分析类别平衡
    analyze_class_balance()
    
    # 生成修复的LOSO分割
    generate_fixed_loso_splits()
    
    # 创建修复的训练脚本
    create_balanced_training_script()
    
    print("\n" + "="*80)
    print("修复完成！")
    print("="*80)
    print("下一步:")
    print("1. 检查生成的分割文件")
    print("2. 运行: python run_intra_rvi38_fixed.py")
    print("3. 检查结果是否合理")

if __name__ == "__main__":
    main()
