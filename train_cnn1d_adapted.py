import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time
import random
from tqdm import tqdm

# 添加混合精度训练支持
from torch.amp import autocast, GradScaler

# 添加项目路径
sys.path.append('.')

from feeders.feeder_infant import FeederInfant
from model.CNN1D import CNN1D

def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    # 转换为numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # 将概率转换为预测标签
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    accuracy = accuracy_score(y_true, y_pred_binary)
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    
    # 计算平衡准确率
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    balanced_accuracy = (sensitivity + specificity) / 2
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'balanced_accuracy': balanced_accuracy,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

def train_epoch(model, train_loader, criterion, optimizer, device, epoch, total_epochs, scaler=None):
    """训练一个epoch - 使用混合精度训练加速"""
    model.train()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    # 创建进度条
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{total_epochs}', 
                leave=False, ncols=100)
    
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device).float(), target.to(device).float()
        # 确保target是1D张量，处理batch_size=1的情况
        if target.dim() == 0:
            target = target.unsqueeze(0)
        elif target.dim() > 1:
            target = target.squeeze()
        
        # 使用混合精度训练
        with autocast('cuda'):
            output = model(data)
            # 确保target和output形状匹配
            if output.shape != target.shape:
                target = target.view_as(output)
            loss = criterion(output, target)
        
        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        
        # 收集预测结果
        predictions = torch.sigmoid(output).detach().cpu().numpy()
        # 处理标量情况
        if predictions.ndim == 0:
            predictions = [predictions.item()]
        else:
            predictions = predictions.tolist()
        
        target_np = target.cpu().numpy()
        if target_np.ndim == 0:
            target_np = [target_np.item()]
        else:
            target_np = target_np.tolist()
        
        all_predictions.extend(predictions)
        all_labels.extend(target_np)
        
        # 更新进度条
        avg_loss_so_far = total_loss / (batch_idx + 1)
        pbar.set_postfix({'Loss': f'{avg_loss_so_far:.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    metrics = calculate_metrics(all_labels, all_predictions)
    
    return avg_loss, metrics

def validate(model, val_loader, criterion, device, scaler=None):
    """验证模型"""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device).float(), target.to(device).float()
            # 确保target是1D张量
            if target.dim() == 0:
                target = target.unsqueeze(0)
            elif target.dim() > 1:
                target = target.squeeze()
            
            with autocast('cuda'):
                output = model(data)
                # 确保target和output形状匹配
                if output.shape != target.shape:
                    target = target.view_as(output)
                loss = criterion(output, target)
            
            total_loss += loss.item()
            
            predictions = torch.sigmoid(output).cpu().numpy()
            # 处理标量情况
            if predictions.ndim == 0:
                predictions = [predictions.item()]
            else:
                predictions = predictions.tolist()
            
            target_np = target.cpu().numpy()
            if target_np.ndim == 0:
                target_np = [target_np.item()]
            else:
                target_np = target_np.tolist()
            
            all_predictions.extend(predictions)
            all_labels.extend(target_np)
    
    avg_loss = total_loss / len(val_loader)
    metrics = calculate_metrics(all_labels, all_predictions)
    
    return avg_loss, metrics

def test(model, test_loader, device):
    """测试模型"""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device).float(), target.to(device).float()
            # 确保target是1D张量
            if target.dim() == 0:
                target = target.unsqueeze(0)
            elif target.dim() > 1:
                target = target.squeeze()
            
            with autocast('cuda'):
                output = model(data)
            
            predictions = torch.sigmoid(output).cpu().numpy()
            # 处理标量情况
            if predictions.ndim == 0:
                predictions = [predictions.item()]
            else:
                predictions = predictions.tolist()
            
            target_np = target.cpu().numpy()
            if target_np.ndim == 0:
                target_np = [target_np.item()]
            else:
                target_np = target_np.tolist()
            
            all_predictions.extend(predictions)
            all_labels.extend(target_np)
    
    metrics = calculate_metrics(all_labels, all_predictions)
    
    return metrics, all_predictions, all_labels

def main():
    # 设置随机种子
    set_seed(42)
    
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 训练参数 - 根据导师要求，保持与HD-GCN实验一致的数据处理流程
    batch_size = 16  # 平衡训练稳定性和速度
    learning_rate = 0.001
    num_epochs = 200  # 减少epoch数，因为数据集更大
    patience = 20  # 增加patience，给模型更多收敛时间
    max_frames = 250  # 保持与HD-GCN一致
    
    # 启用CUDA优化
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    
    # 创建结果目录
    results_dir = 'results/intra_new_cnn1d_baseline_improved'
    os.makedirs(results_dir, exist_ok=True)
    
    # 记录总训练时间
    total_start_time = time.time()
    fold_times = []
    all_fold_results = []
    
    print(f"{'='*50}")
    print("开始训练1D-CNN Baseline - 与HD-GCN实验保持一致的数据处理流程")
    print(f"{'='*50}")
    
    # 9折交叉验证
    for fold in range(1, 10):
        fold_start_time = time.time()
        print(f"\n开始训练第 {fold} 折 (共9折)")
        print(f"{'='*50}")
        
        # 加载数据 - 使用与HD-GCN相同的数据分割
        # 优先使用subject_strict分割，如果不存在则使用9fold
        splits_dir = 'data_splits/New_Public_Dataset/9fold_subject_strict'
        if not os.path.exists(splits_dir) or not os.listdir(splits_dir):
            splits_dir = 'data_splits/New_Public_Dataset/9fold'
        
        train_list_file = os.path.join(splits_dir, f'train_list_fold_{fold}.txt')
        val_list_file = os.path.join(splits_dir, f'val_list_fold_{fold}.txt')
        test_list_file = os.path.join(splits_dir, f'test_list_fold_{fold}.txt')
        
        # 创建数据集 - 使用正确的FeederInfant参数
        data_dir = 'processed_data/New_Public_Dataset'
        train_dataset = FeederInfant(data_dir, train_list=train_list_file, max_frames=max_frames, train=True)
        val_dataset = FeederInfant(data_dir, test_list=val_list_file, max_frames=max_frames, train=False)
        test_dataset = FeederInfant(data_dir, test_list=test_list_file, max_frames=max_frames, train=False)
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")
        print(f"测试集大小: {len(test_dataset)}")
        print(f"批次大小: {batch_size}")
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                num_workers=8, pin_memory=True, persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                              num_workers=8, pin_memory=True, persistent_workers=True)
        
        # 训练多个模型并选择最佳
        best_val_loss = float('inf')
        best_model_state = None
        best_run = 0
        
        # 根据导师要求，运行10次以提高模型选择稳定性
        for run in range(10):
            print(f"\n--- 第 {fold} 折，第 {run+1}/10 次运行 ---")
            
            # 创建模型
            model = CNN1D().to(device)
            
            # 损失函数和优化器
            criterion = nn.BCEWithLogitsLoss()
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            # 添加学习率调度器，轻微改进训练稳定性
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
            
            # 混合精度训练
            scaler = GradScaler('cuda')
            
            # 早停相关变量
            run_best_val_loss = float('inf')
            run_patience_counter = 0
            
            # 创建epoch进度条
            epoch_pbar = tqdm(range(num_epochs), desc=f'Fold {fold} Run {run+1}/10', 
                             leave=True, ncols=100, position=0)
            
            for epoch in epoch_pbar:
                # 训练
                train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs, scaler)
                
                # 验证
                val_loss, val_metrics = validate(model, val_loader, criterion, device, scaler)
                
                # 早停检查（运行级别）
                if val_loss < run_best_val_loss:
                    run_best_val_loss = val_loss
                    run_patience_counter = 0
                else:
                    run_patience_counter += 1
                
                # 更新学习率调度器
                scheduler.step(val_loss)
                
                # 更新全局最佳模型
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict().copy()
                    best_run = run + 1
                
                # 检查是否早停
                if run_patience_counter >= patience:
                    print(f"早停在第 {epoch+1} 轮")
                    break
                
                # 更新epoch进度条
                epoch_pbar.set_postfix({
                    'Train Loss': f'{train_loss:.4f}',
                    'Val Loss': f'{val_loss:.4f}',
                    'Val Acc': f'{val_metrics["accuracy"]:.4f}',
                    'Val Bal Acc': f'{val_metrics["balanced_accuracy"]:.4f}'
                })
            
            # 清理内存
            del model, optimizer, scheduler, scaler
            torch.cuda.empty_cache()
        
        # 加载最佳模型进行测试
        print(f"\n使用第 {best_run} 次运行的最佳模型进行测试")
        model = CNN1D().to(device)
        model.load_state_dict(best_model_state)
        
        # 重新创建测试数据加载器
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                               num_workers=8, pin_memory=True, persistent_workers=True)
        
        # 测试
        test_metrics, test_predictions, test_labels = test(model, test_loader, device)
        
        # 计算当前折的训练时间
        fold_time = time.time() - fold_start_time
        fold_times.append(fold_time)
        avg_fold_time = sum(fold_times) / len(fold_times)
        remaining_folds = 9 - fold
        estimated_remaining_time = remaining_folds * avg_fold_time
        
        print(f"\n第 {fold} 折测试结果:")
        print(f"Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Precision: {test_metrics['precision']:.4f}")
        print(f"Recall: {test_metrics['recall']:.4f}")
        print(f"F1-Score: {test_metrics['f1']:.4f}")
        print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
        print(f"Sensitivity: {test_metrics['sensitivity']:.4f}")
        print(f"Specificity: {test_metrics['specificity']:.4f}")
        print(f"当前折用时: {fold_time/60:.1f}分钟")
        print(f"预计剩余时间: {estimated_remaining_time/60:.1f}分钟")
        
        # 保存结果
        fold_result = {
            'fold': fold,
            'best_run': best_run,
            'best_val_loss': best_val_loss,
            **test_metrics
        }
        all_fold_results.append(fold_result)
        
        # 保存预测结果
        predictions_df = pd.DataFrame({
            'true_label': test_labels,
            'predicted_prob': test_predictions,
            'predicted_label': (np.array(test_predictions) > 0.5).astype(int)
        })
        predictions_df.to_csv(os.path.join(results_dir, f'predictions_fold_{fold}.csv'), index=False)
        
        # 保存模型
        torch.save(best_model_state, os.path.join(results_dir, f'model_fold_{fold}.pth'))
        
        # 清理内存
        del model, test_loader
        torch.cuda.empty_cache()
    
    # 计算总训练时间
    total_time = time.time() - total_start_time
    
    # 计算平均结果
    results_df = pd.DataFrame(all_fold_results)
    mean_results = results_df.mean(numeric_only=True)
    std_results = results_df.std(numeric_only=True)
    
    print(f"\n{'='*50}")
    print("9折交叉验证平均结果 (1D-CNN Baseline):")
    print(f"{'='*50}")
    print(f"Accuracy: {mean_results['accuracy']:.4f} ± {std_results['accuracy']:.4f}")
    print(f"Precision: {mean_results['precision']:.4f} ± {std_results['precision']:.4f}")
    print(f"Recall: {mean_results['recall']:.4f} ± {std_results['recall']:.4f}")
    print(f"F1-Score: {mean_results['f1']:.4f} ± {std_results['f1']:.4f}")
    print(f"Balanced Accuracy: {mean_results['balanced_accuracy']:.4f} ± {std_results['balanced_accuracy']:.4f}")
    print(f"Sensitivity: {mean_results['sensitivity']:.4f} ± {std_results['sensitivity']:.4f}")
    print(f"Specificity: {mean_results['specificity']:.4f} ± {std_results['specificity']:.4f}")
    print(f"总训练时间: {total_time/3600:.1f}小时 ({total_time/60:.1f}分钟)")
    print(f"平均每折用时: {total_time/9/60:.1f}分钟")
    
    # 保存总结果
    results_df.to_csv(os.path.join(results_dir, 'all_fold_results.csv'), index=False)
    
    # 保存平均结果
    summary_results = pd.DataFrame({
        'metric': ['accuracy', 'precision', 'recall', 'f1', 'balanced_accuracy', 'sensitivity', 'specificity'],
        'mean': [mean_results['accuracy'], mean_results['precision'], mean_results['recall'], 
                mean_results['f1'], mean_results['balanced_accuracy'], mean_results['sensitivity'], mean_results['specificity']],
        'std': [std_results['accuracy'], std_results['precision'], std_results['recall'], 
               std_results['f1'], std_results['balanced_accuracy'], std_results['sensitivity'], std_results['specificity']]
    })
    summary_results.to_csv(os.path.join(results_dir, 'summary_results.csv'), index=False)
    
    print(f"\n结果已保存到: {results_dir}")

if __name__ == '__main__':
    main()
