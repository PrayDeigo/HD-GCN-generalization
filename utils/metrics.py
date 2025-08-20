"""
评估指标计算和保存工具
仅输出以下指标：Accuracy, Sensitivity, Specificity, F1-Score, AUC-ROC
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def calculate_metrics(y_true, y_pred, y_score=None, num_classes=2):
    """
    计算评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_score: 预测分数（用于计算AUC-ROC）
        num_classes: 类别数量
    
    Returns:
        dict: 包含各项指标的字典
    """
    # 确保输入是numpy数组并展平为一维
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 计算混淆矩阵（固定标签集合，避免单类样本形状退化）
    try:
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    except Exception:
        cm = confusion_matrix(y_true, y_pred)
    # 不打印混淆矩阵，仅用于内部计算
    
    # 对于二分类问题
    if num_classes == 2:
        # 从混淆矩阵中提取值
        try:
            # 保证为2x2矩阵
            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
            else:
                # 退化情形，补齐为2x2
                full = np.zeros((2, 2), dtype=int)
                s0, s1 = cm.shape
                full[:s0, :s1] = cm
                tn, fp, fn, tp = full.ravel()
            print(f"\n混淆矩阵详情:")
            print(f"True Negative (TN): {tn}")
            print(f"False Positive (FP): {fp}")
            print(f"False Negative (FN): {fn}")
            print(f"True Positive (TP): {tp}")
            
            # 计算特异性 (Specificity) = TN / (TN + FP)
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # 计算灵敏度/召回率 (Sensitivity/Recall) = TP / (TP + FN)
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            
        except ValueError as e:
            print(f"\n警告: 计算混淆矩阵时出错: {e}")
            specificity = 0
            sensitivity = 0
    else:
        # 对于多分类问题，使用macro平均
        specificity = 0  # 多分类不计算特异性
        sensitivity = recall_score(y_true, y_pred, average='macro')
    
    # 计算准确率
    accuracy = accuracy_score(y_true, y_pred)
    
    # 计算F1分数
    try:
        f1 = f1_score(y_true, y_pred, average='binary' if num_classes == 2 else 'macro', zero_division=0)
    except Exception as e:
        print(f"\n警告: 计算F1分数时出错: {e}")
        f1 = 0
    
    # 计算AUC-ROC（如果提供了预测分数）
    if y_score is not None and num_classes == 2:
        try:
            # 仅当两类都出现时才计算AUC
            if len(np.unique(y_true)) == 2:
                auc_roc = roc_auc_score(y_true, y_score)
            else:
                print("\n提示: 测试集中仅包含单一类别，AUC-ROC不适用，记为0")
                auc_roc = 0
        except ValueError as e:
            print(f"\n警告: 计算AUC-ROC时出错: {e}")
            auc_roc = 0
    else:
        auc_roc = 0
    
    # 仅返回要求的指标
    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,  # 也称为召回率
        'specificity': specificity,
        'f1_score': f1,
        'auc_roc': auc_roc
    }

def print_metrics(metrics, title="评估结果"):
    """
    打印评估指标
    
    Args:
        metrics: 指标字典
        title: 标题
    """
    print(f"\n{title}")
    print("=" * 50)
    print(f"准确率 (Accuracy):     {metrics['accuracy']:.4f}")
    print(f"灵敏度 (Sensitivity):  {metrics['sensitivity']:.4f}")
    print(f"特异性 (Specificity):  {metrics['specificity']:.4f}")
    print(f"F1分数 (F1-Score):     {metrics['f1_score']:.4f}")
    print(f"AUC-ROC:               {metrics['auc_roc']:.4f}")
    print("=" * 50)

def save_metrics_to_csv(metrics, save_path, experiment_name="", dataset_name=""):
    """
    将评估指标保存到CSV文件
    
    Args:
        metrics: 指标字典
        save_path: 保存路径
        experiment_name: 实验名称
        dataset_name: 数据集名称
    """
    import csv
    import os
    
    # 确保目录存在
    save_dir = os.path.dirname(save_path)
    if save_dir:  # 只有当目录名不为空时才创建目录
        os.makedirs(save_dir, exist_ok=True)
    
    # 定义表头
    header = ['Experiment', 'Dataset', 'Accuracy', 'Sensitivity', 'Specificity', 'F1_Score', 'AUC_ROC']
    
    # 准备要写入的数据行
    row = [
        experiment_name,
        dataset_name,
        f"{metrics['accuracy']:.4f}",
        f"{metrics['sensitivity']:.4f}",
        f"{metrics['specificity']:.4f}",
        f"{metrics['f1_score']:.4f}",
        f"{metrics['auc_roc']:.4f}"
    ]
    
    # 直接写入文件（覆盖模式）
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)  # 写入表头
        writer.writerow(row)     # 写入数据

def calculate_generalization_gap(domain_performance, cross_domain_performance):
    """
    计算泛化差距
    
    Args:
        domain_performance: 域内性能指标字典
        cross_domain_performance: 跨域性能指标字典
    Returns:
        dict: 泛化差距字典
    """
    gap = {}
    for metric in ['accuracy', 'sensitivity', 'specificity', 'f1_score', 'auc_roc']:
        if metric in domain_performance and metric in cross_domain_performance:
            gap[metric] = domain_performance[metric] - cross_domain_performance[metric]
    
    return gap

def print_generalization_gap(gap, title="泛化差距"):
    """
    打印泛化差距
    
    Args:
        gap: 泛化差距字典
        title: 标题
    """
    print(f"\n{title}")
    print("=" * 50)
    for metric, value in gap.items():
        print(f"{metric}: {value:.4f}")
    print("=" * 50)