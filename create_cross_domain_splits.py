#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨域实验数据分割脚本
包括：
1. Cross-RVI38-New: RVI-38训练，新数据集测试
2. Cross-New-RVI38: 新数据集训练，RVI-38测试

注意：按样本（motions）分割，不是按受试者分割
"""

import os
import csv
import numpy as np
import random
from collections import defaultdict

def create_cross_domain_splits(rvi38_csv, new_csv, output_dir, n_runs=3, seed=42):
    """
    创建跨域实验的数据分割
    
    Args:
        rvi38_csv: RVI-38数据集的labels_with_subject.csv路径
        new_csv: 新数据集的labels_with_subject.csv路径
        output_dir: 输出目录
        n_runs: 运行次数
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # 读取RVI-38数据
    with open(rvi38_csv, 'r') as f:
        reader = csv.DictReader(f)
        rvi38_rows = list(reader)
    
    # 读取新数据集
    with open(new_csv, 'r') as f:
        reader = csv.DictReader(f)
        new_rows = list(reader)
    
    # 按标签分组样本
    def group_by_label(rows):
        pos_samples = []
        neg_samples = []
        for row in rows:
            if int(row['label']) == 1:
                pos_samples.append(row)
            else:
                neg_samples.append(row)
        return pos_samples, neg_samples
    
    rvi38_pos_samples, rvi38_neg_samples = group_by_label(rvi38_rows)
    new_pos_samples, new_neg_samples = group_by_label(new_rows)
    
    print(f"RVI-38: 正样本 {len(rvi38_pos_samples)} 个, 负样本 {len(rvi38_neg_samples)} 个")
    print(f"新数据集: 正样本 {len(new_pos_samples)} 个, 负样本 {len(new_neg_samples)} 个")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 为每个运行创建分割
    for run in range(n_runs):
        print(f"\n创建第 {run+1} 次运行的分割...")
        
        # 1. Cross-RVI38-New: RVI-38训练，新数据集测试
        print("  创建 Cross-RVI38-New 分割...")
        
        # 随机选择1个正样本和1个负样本作为验证集
        val_pos_sample = random.choice(rvi38_pos_samples)
        val_neg_sample = random.choice(rvi38_neg_samples)
        val_samples = [val_pos_sample, val_neg_sample]
        
        # 其余36个样本作为训练集（导师要求：the rest of 36 RVI motions as training）
        remaining_pos_samples = [s for s in rvi38_pos_samples if s != val_pos_sample]
        remaining_neg_samples = [s for s in rvi38_neg_samples if s != val_neg_sample]
        train_samples = remaining_pos_samples + remaining_neg_samples
        
        # 所有新数据集作为测试集
        test_samples = new_rows
        
        # 保存Cross-RVI38-New的分割
        cross_rvi38_new_dir = os.path.join(output_dir, f'cross_rvi38_new_run_{run+1}')
        os.makedirs(cross_rvi38_new_dir, exist_ok=True)
        
        # 保存验证集选择（确保可重复性）
        val_selection_path = os.path.join(cross_rvi38_new_dir, 'val_selection.txt')
        with open(val_selection_path, 'w') as f:
            f.write(f"val_pos_sample: {val_pos_sample['filename']}\n")
            f.write(f"val_neg_sample: {val_neg_sample['filename']}\n")
        
        # 生成文件列表
        def write_file_list(samples, filename, output_dir):
            filepath = os.path.join(output_dir, filename)
            with open(filepath, 'w') as f:
                for sample in samples:
                    f.write(f"{sample['filename']}\n")
        
        write_file_list(train_samples, 'train_list.txt', cross_rvi38_new_dir)
        write_file_list(val_samples, 'val_list.txt', cross_rvi38_new_dir)
        write_file_list(test_samples, 'test_list.txt', cross_rvi38_new_dir)
        
        print(f"    Cross-RVI38-New 训练集: {len(train_samples)} 样本")
        print(f"    Cross-RVI38-New 验证集: {len(val_samples)} 样本")
        print(f"    Cross-RVI38-New 测试集: {len(test_samples)} 样本")
        
        # 2. Cross-New-RVI38: 新数据集训练，RVI-38测试
        print("  创建 Cross-New-RVI38 分割...")
        
        # 随机选择10%的正样本和10%的负样本作为验证集
        val_pos_count = max(1, int(len(new_pos_samples) * 0.1))
        val_neg_count = max(1, int(len(new_neg_samples) * 0.1))
        
        val_pos_samples_new = random.sample(new_pos_samples, val_pos_count)
        val_neg_samples_new = random.sample(new_neg_samples, val_neg_count)
        val_samples_new = val_pos_samples_new + val_neg_samples_new
        
        # 其余80%作为训练集
        remaining_pos_samples_new = [s for s in new_pos_samples if s not in val_pos_samples_new]
        remaining_neg_samples_new = [s for s in new_neg_samples if s not in val_neg_samples_new]
        train_samples_new = remaining_pos_samples_new + remaining_neg_samples_new
        
        # 所有RVI-38作为测试集
        test_samples_rvi38 = rvi38_rows
        
        # 保存Cross-New-RVI38的分割
        cross_new_rvi38_dir = os.path.join(output_dir, f'cross_new_rvi38_run_{run+1}')
        os.makedirs(cross_new_rvi38_dir, exist_ok=True)
        
        # 保存验证集选择
        val_selection_path_new = os.path.join(cross_new_rvi38_dir, 'val_selection.txt')
        with open(val_selection_path_new, 'w') as f:
            f.write(f"val_pos_samples: {[s['filename'] for s in val_pos_samples_new]}\n")
            f.write(f"val_neg_samples: {[s['filename'] for s in val_neg_samples_new]}\n")
        
        # 生成文件列表
        write_file_list(train_samples_new, 'train_list.txt', cross_new_rvi38_dir)
        write_file_list(val_samples_new, 'val_list.txt', cross_new_rvi38_dir)
        write_file_list(test_samples_rvi38, 'test_list.txt', cross_new_rvi38_dir)
        
        print(f"    Cross-New-RVI38 训练集: {len(train_samples_new)} 样本")
        print(f"    Cross-New-RVI38 验证集: {len(val_samples_new)} 样本")
        print(f"    Cross-New-RVI38 测试集: {len(test_samples_rvi38)} 样本")
        
        print("-" * 50)

def main():
    """主函数"""
    print("正在创建跨域实验数据分割...")
    
    create_cross_domain_splits(
        rvi38_csv='processed_data/RVI_38/labels_with_subject.csv',
        new_csv='processed_data/New_Public_Dataset/labels_with_subject.csv',
        output_dir='data_splits/cross_domain/',
        n_runs=3,
        seed=42
    )
    
    print("跨域实验数据分割完成！")

if __name__ == '__main__':
    main() 
# -*- coding: utf-8 -*-
"""
跨域实验数据分割脚本
包括：
1. Cross-RVI38-New: RVI-38训练，新数据集测试
2. Cross-New-RVI38: 新数据集训练，RVI-38测试

注意：按样本（motions）分割，不是按受试者分割
"""

import os
import csv
import numpy as np
import random
from collections import defaultdict

def create_cross_domain_splits(rvi38_csv, new_csv, output_dir, n_runs=3, seed=42):
    """
    创建跨域实验的数据分割
    
    Args:
        rvi38_csv: RVI-38数据集的labels_with_subject.csv路径
        new_csv: 新数据集的labels_with_subject.csv路径
        output_dir: 输出目录
        n_runs: 运行次数
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # 读取RVI-38数据
    with open(rvi38_csv, 'r') as f:
        reader = csv.DictReader(f)
        rvi38_rows = list(reader)
    
    # 读取新数据集
    with open(new_csv, 'r') as f:
        reader = csv.DictReader(f)
        new_rows = list(reader)
    
    # 按标签分组样本
    def group_by_label(rows):
        pos_samples = []
        neg_samples = []
        for row in rows:
            if int(row['label']) == 1:
                pos_samples.append(row)
            else:
                neg_samples.append(row)
        return pos_samples, neg_samples
    
    rvi38_pos_samples, rvi38_neg_samples = group_by_label(rvi38_rows)
    new_pos_samples, new_neg_samples = group_by_label(new_rows)
    
    print(f"RVI-38: 正样本 {len(rvi38_pos_samples)} 个, 负样本 {len(rvi38_neg_samples)} 个")
    print(f"新数据集: 正样本 {len(new_pos_samples)} 个, 负样本 {len(new_neg_samples)} 个")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 为每个运行创建分割
    for run in range(n_runs):
        print(f"\n创建第 {run+1} 次运行的分割...")
        
        # 1. Cross-RVI38-New: RVI-38训练，新数据集测试
        print("  创建 Cross-RVI38-New 分割...")
        
        # 随机选择1个正样本和1个负样本作为验证集
        val_pos_sample = random.choice(rvi38_pos_samples)
        val_neg_sample = random.choice(rvi38_neg_samples)
        val_samples = [val_pos_sample, val_neg_sample]
        
        # 其余36个样本作为训练集（导师要求：the rest of 36 RVI motions as training）
        remaining_pos_samples = [s for s in rvi38_pos_samples if s != val_pos_sample]
        remaining_neg_samples = [s for s in rvi38_neg_samples if s != val_neg_sample]
        train_samples = remaining_pos_samples + remaining_neg_samples
        
        # 所有新数据集作为测试集
        test_samples = new_rows
        
        # 保存Cross-RVI38-New的分割
        cross_rvi38_new_dir = os.path.join(output_dir, f'cross_rvi38_new_run_{run+1}')
        os.makedirs(cross_rvi38_new_dir, exist_ok=True)
        
        # 保存验证集选择（确保可重复性）
        val_selection_path = os.path.join(cross_rvi38_new_dir, 'val_selection.txt')
        with open(val_selection_path, 'w') as f:
            f.write(f"val_pos_sample: {val_pos_sample['filename']}\n")
            f.write(f"val_neg_sample: {val_neg_sample['filename']}\n")
        
        # 生成文件列表
        def write_file_list(samples, filename, output_dir):
            filepath = os.path.join(output_dir, filename)
            with open(filepath, 'w') as f:
                for sample in samples:
                    f.write(f"{sample['filename']}\n")
        
        write_file_list(train_samples, 'train_list.txt', cross_rvi38_new_dir)
        write_file_list(val_samples, 'val_list.txt', cross_rvi38_new_dir)
        write_file_list(test_samples, 'test_list.txt', cross_rvi38_new_dir)
        
        print(f"    Cross-RVI38-New 训练集: {len(train_samples)} 样本")
        print(f"    Cross-RVI38-New 验证集: {len(val_samples)} 样本")
        print(f"    Cross-RVI38-New 测试集: {len(test_samples)} 样本")
        
        # 2. Cross-New-RVI38: 新数据集训练，RVI-38测试
        print("  创建 Cross-New-RVI38 分割...")
        
        # 随机选择10%的正样本和10%的负样本作为验证集
        val_pos_count = max(1, int(len(new_pos_samples) * 0.1))
        val_neg_count = max(1, int(len(new_neg_samples) * 0.1))
        
        val_pos_samples_new = random.sample(new_pos_samples, val_pos_count)
        val_neg_samples_new = random.sample(new_neg_samples, val_neg_count)
        val_samples_new = val_pos_samples_new + val_neg_samples_new
        
        # 其余80%作为训练集
        remaining_pos_samples_new = [s for s in new_pos_samples if s not in val_pos_samples_new]
        remaining_neg_samples_new = [s for s in new_neg_samples if s not in val_neg_samples_new]
        train_samples_new = remaining_pos_samples_new + remaining_neg_samples_new
        
        # 所有RVI-38作为测试集
        test_samples_rvi38 = rvi38_rows
        
        # 保存Cross-New-RVI38的分割
        cross_new_rvi38_dir = os.path.join(output_dir, f'cross_new_rvi38_run_{run+1}')
        os.makedirs(cross_new_rvi38_dir, exist_ok=True)
        
        # 保存验证集选择
        val_selection_path_new = os.path.join(cross_new_rvi38_dir, 'val_selection.txt')
        with open(val_selection_path_new, 'w') as f:
            f.write(f"val_pos_samples: {[s['filename'] for s in val_pos_samples_new]}\n")
            f.write(f"val_neg_samples: {[s['filename'] for s in val_neg_samples_new]}\n")
        
        # 生成文件列表
        write_file_list(train_samples_new, 'train_list.txt', cross_new_rvi38_dir)
        write_file_list(val_samples_new, 'val_list.txt', cross_new_rvi38_dir)
        write_file_list(test_samples_rvi38, 'test_list.txt', cross_new_rvi38_dir)
        
        print(f"    Cross-New-RVI38 训练集: {len(train_samples_new)} 样本")
        print(f"    Cross-New-RVI38 验证集: {len(val_samples_new)} 样本")
        print(f"    Cross-New-RVI38 测试集: {len(test_samples_rvi38)} 样本")
        
        print("-" * 50)

def main():
    """主函数"""
    print("正在创建跨域实验数据分割...")
    
    create_cross_domain_splits(
        rvi38_csv='processed_data/RVI_38/labels_with_subject.csv',
        new_csv='processed_data/New_Public_Dataset/labels_with_subject.csv',
        output_dir='data_splits/cross_domain/',
        n_runs=3,
        seed=42
    )
    
    print("跨域实验数据分割完成！")

if __name__ == '__main__':
    main() 