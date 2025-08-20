#!/usr/bin/env python3
"""
Cross-RVI38-New 实验脚本（优化版本）
跨域：RVI-38训练，新数据集测试（3个模型）
使用微批处理优化内存使用，保持有效批量大小为8
"""

import subprocess
import os
import time
import sys
import pandas as pd
import numpy as np

def run_cross_rvi38_new_experiment():
    """运行Cross-RVI38-New实验（3个模型）- 优化版本"""
    print("\n" + "="*80)
    print("开始Cross-RVI38-New实验（3个模型）- 优化版本")
    print("使用微批处理优化内存使用，保持有效批量大小为8")
    print("="*80)
    
    # 创建结果目录
    os.makedirs("results/cross_rvi38_new_optimized", exist_ok=True)
    
    success_count = 0
    all_results = []
    
    for run_id in range(1, 4):
        print(f"\n运行Cross-RVI38-New实验 {run_id}/3")
        
        cmd = [
            "python", "main_infant.py",
            "--data_dir", "processed_data/",
            "--train_list", f"data_splits/cross_domain/cross_rvi38_new_run_{run_id}/train_list.txt",
            "--val_list", f"data_splits/cross_domain/cross_rvi38_new_run_{run_id}/val_list.txt",
            "--test_list", f"data_splits/cross_domain/cross_rvi38_new_run_{run_id}/test_list.txt",
            "--epochs", "25",  # 保持增加训练轮数
            "--batch_size", "8",  # 恢复原始批量大小
            "--lr", "0.001",  # 保持原始学习率
            "--num_workers", "4",
            "--prefetch_factor", "2",
            # 保持导师要求的设置：RVI-38训练用原始长度，新数据集测试固定250帧
            "--max_frames_train", "6000",
            "--max_frames_eval", "250",
            # 使用微批处理：微批大小=2，梯度累积=4，有效批量=8
            "--micro_batch_size", "2",
            "--grad_accum_steps", "4",
            "--experiment_name", f"cross_rvi38_new_optimized_run_{run_id}",
            "--save_results", f"results/cross_rvi38_new_optimized/results_run_{run_id}.csv",
            "--monitor_gpu"
        ]
        
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=False)
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"Cross-RVI38-New Optimized Run {run_id} 完成，用时: {elapsed/60:.1f}分钟")
            success_count += 1
            
            # 读取并收集结果
            result_file = f"results/cross_rvi38_new_optimized/results_run_{run_id}.csv"
            if os.path.exists(result_file):
                try:
                    df = pd.read_csv(result_file)
                    if not df.empty:
                        result_data = {
                            'run_id': run_id,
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
            print(f"Cross-RVI38-New Optimized Run {run_id} 失败")
    
    print(f"\nCross-RVI38-New Optimized实验完成！成功运行 {success_count}/3 个模型")
    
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
        results_df.to_csv("results/cross_rvi38_new_optimized/all_run_results.csv", index=False)
        
        summary_df = pd.DataFrame(summary_stats).T
        summary_df.columns = ['mean', 'std']
        summary_df.to_csv("results/cross_rvi38_new_optimized/run_summary_stats.csv")
        
        # 打印汇总结果
        print("\n" + "="*80)
        print("Cross-RVI38-New Optimized实验结果汇总（平均值±标准差）:")
        print("="*80)
        for metric, stats in summary_stats.items():
            print(f"{metric.upper()}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        print(f"\n详细结果已保存:")
        print(f"  - 所有结果: results/cross_rvi38_new_optimized/all_run_results.csv")
        print(f"  - 统计汇总: results/cross_rvi38_new_optimized/run_summary_stats.csv")
    
    return success_count == 3

def compare_all_versions():
    """比较所有版本的结果"""
    print("\n" + "="*80)
    print("所有版本结果比较")
    print("="*80)
    
    versions = {
        '原始版本': "results/cross_rvi38_new/run_summary_stats.csv",
        '保守改进': "results/cross_rvi38_new_conservative/run_summary_stats.csv",
        '优化版本': "results/cross_rvi38_new_optimized/run_summary_stats.csv"
    }
    
    results = {}
    for name, file_path in versions.items():
        if os.path.exists(file_path):
            results[name] = pd.read_csv(file_path, index_col=0)
    
    if len(results) >= 2:
        print(f"{'指标':<15} {'原始版本':<15} {'保守改进':<15} {'优化版本':<15}")
        print("-" * 60)
        
        for metric in ['accuracy', 'sensitivity', 'specificity', 'f1_score', 'auc_roc']:
            line = f"{metric.upper():<15}"
            for name in ['原始版本', '保守改进', '优化版本']:
                if name in results and metric in results[name].index:
                    val = results[name].loc[metric, 'mean']
                    line += f"{val:<15.4f}"
                else:
                    line += f"{'N/A':<15}"
            print(line)
    else:
        print("缺少比较文件，请先运行相应版本的实验")

def main():
    """主函数"""
    print("Cross-RVI38-New 优化实验脚本")
    print("="*80)
    print("实验类型: 跨域：RVI-38训练，新数据集测试（3个模型）")
    print("优化策略:")
    print("1. 保持导师要求的数据设置")
    print("2. 增加训练轮数 (20→25)")
    print("3. 恢复原始批量大小 (8)")
    print("4. 使用微批处理优化内存 (micro_batch=2, grad_accum=4)")
    print("5. 保持原始学习率")
    print("="*80)
    
    # 运行实验
    success = run_cross_rvi38_new_experiment()
    
    # 比较所有版本
    compare_all_versions()
    
    # 输出最终结果
    print("\n" + "="*80)
    print("Cross-RVI38-New优化实验完成！")
    print("="*80)
    status = "成功" if success else "失败"
    print(f"实验状态: {status}")
    
    if success:
        print("\n优化策略分析:")
        print("1. 微批处理优势: 降低内存使用，提高训练稳定性")
        print("2. 保持有效批量=8: 维持原始训练动态")
        print("3. 增加训练轮数: 给模型更多学习时间")
        print("4. 数据增强: 自动启用，提高泛化能力")

if __name__ == "__main__":
    main()
