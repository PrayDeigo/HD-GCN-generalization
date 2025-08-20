import torch
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler
from feeders.feeder_infant import FeederInfant
from model.HDGCN import Model
from graph.infant_hierarchy import InfantSkeleton
from utils.metrics import calculate_metrics, print_metrics, save_metrics_to_csv
import argparse
import os
import numpy as np
from tqdm import tqdm
import time
import sys
import psutil
import random

# === 设置随机种子确保可重复性 ===
def set_seed(seed=42):
    """设置所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# 设置默认随机种子
set_seed(42)

# === 混合精度训练相关导入，自动兼容所有PyTorch版本 ===
try:
    from torch.amp import autocast, GradScaler
    _use_amp = 'amp'
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
    _use_amp = 'cuda.amp'
# === 启用cudnn benchmark加速 ===
torch.backends.cudnn.benchmark = True

# === CUDA内存优化设置 ===
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def print_gpu_memory():
    """打印GPU内存使用情况"""
    if torch.cuda.is_available():
        print(f"GPU内存: {torch.cuda.memory_allocated()/1024**3:.2f}GB / {torch.cuda.memory_reserved()/1024**3:.2f}GB")
        # 移除对pynvml的依赖
        # print(f"GPU利用率: {torch.cuda.utilization()}%")

def print_system_memory():
    """打印系统内存使用情况"""
    memory = psutil.virtual_memory()
    print(f"系统内存: {memory.used/1024**3:.2f}GB / {memory.total/1024**3:.2f}GB ({memory.percent}%)")

class BalancedBatchSampler:
    """平衡批次采样器，确保每个批次包含相等数量的正负样本"""
    
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # 分离正负样本索引
        self.positive_indices = []
        self.negative_indices = []
        
        for i, label in enumerate(dataset.labels):
            if label == 1:  # 正样本
                self.positive_indices.append(i)
            else:  # 负样本
                self.negative_indices.append(i)
        
        self.positive_indices = np.array(self.positive_indices)
        self.negative_indices = np.array(self.negative_indices)
        
        print(f"数据集统计: 正样本 {len(self.positive_indices)} 个, 负样本 {len(self.negative_indices)} 个")
        
        # 计算每个批次中正负样本的数量
        self.pos_per_batch = batch_size // 2
        self.neg_per_batch = batch_size - self.pos_per_batch
        
        # 计算总批次数 - 修正：确保充分利用所有负样本，正样本重复使用
        # 使用负样本数量来决定批次数，正样本会重复使用
        self.num_batches = len(self.negative_indices) // self.neg_per_batch
        
        print(f"平衡批次设置: 每批次 {self.pos_per_batch} 个正样本 + {self.neg_per_batch} 个负样本")
        print(f"总批次数: {self.num_batches}")
    
    def __iter__(self):
        if self.shuffle:
            # 打乱正负样本索引
            np.random.shuffle(self.positive_indices)
            np.random.shuffle(self.negative_indices)
        
        for i in range(self.num_batches):
            # 从正样本中选择 - 修正：使用模运算确保正样本重复使用
            pos_start = (i * self.pos_per_batch) % len(self.positive_indices)
            pos_end = pos_start + self.pos_per_batch
            if pos_end > len(self.positive_indices):
                # 如果超出范围，从开头继续
                pos_batch = np.concatenate([
                    self.positive_indices[pos_start:],
                    self.positive_indices[:pos_end - len(self.positive_indices)]
                ])
            else:
                pos_batch = self.positive_indices[pos_start:pos_end]
            
            # 从负样本中选择
            neg_start = i * self.neg_per_batch
            neg_end = neg_start + self.neg_per_batch
            neg_batch = self.negative_indices[neg_start:neg_end]
            
            # 合并并打乱批次内的顺序
            batch_indices = np.concatenate([pos_batch, neg_batch])
            np.random.shuffle(batch_indices)
            
            yield batch_indices
    
    def __len__(self):
        return self.num_batches

parser = argparse.ArgumentParser(description='HD-GCN Infant Skeleton Training & Evaluation')
parser.add_argument('--data_dir', type=str, default='processed_data/RVI_38/', help='数据集目录')
parser.add_argument('--train_list', type=str, default=None, help='训练集列表文件路径')
parser.add_argument('--test_list', type=str, default=None, help='测试集列表文件路径')
parser.add_argument('--val_list', type=str, default=None, help='验证集列表文件路径')
parser.add_argument('--num_class', type=int, default=2, help='类别数')
parser.add_argument('--epochs', type=int, default=20, help='训练轮数')
parser.add_argument('--batch_size', type=int, default=8, help='批量大小')
parser.add_argument('--lr', type=float, default=0.001, help='学习率')
parser.add_argument('--num_workers', type=int, default=6, help='DataLoader线程数')
parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='设备')
parser.add_argument('--eval_only', action='store_true', help='仅评估模式，不训练')
parser.add_argument('--weights', type=str, default=None, help='模型权重文件路径')
parser.add_argument('--save_results', type=str, default='results/experiment_results.csv', help='结果保存路径')
parser.add_argument('--experiment_name', type=str, default='', help='实验名称')
parser.add_argument('--dataset_name', type=str, default='', help='数据集名称')
parser.add_argument('--pin_memory', action='store_true', default=True, help='是否使用pin_memory加速')
parser.add_argument('--prefetch_factor', type=int, default=4, help='数据预取因子')
parser.add_argument('--monitor_gpu', action='store_true', default=False, help='监控GPU使用情况')
# 帧长设置：支持训练与评估分离；--max_frames 为兼容参数，若提供则覆盖两者
parser.add_argument('--max_frames', type=int, default=None, help='[兼容] 全局最大时间帧数；若提供将覆盖训练与评估帧长')
parser.add_argument('--max_frames_train', type=int, default=250, help='训练阶段最大时间帧数（默认250）')
parser.add_argument('--max_frames_eval', type=int, default=6000, help='评估/测试阶段最大时间帧数（默认6000，RVI-38原始长度）')
# 微批与梯度累积：保持有效batch不变，降低单步内存占用
parser.add_argument('--micro_batch_size', type=int, default=None, help='单步微批大小；若未设置则根据训练帧长自动选择以避免OOM')
parser.add_argument('--grad_accum_steps', type=int, default=None, help='梯度累积步数；若未设置则由batch_size与micro_batch_size推断')
# 新增：平衡采样选项
parser.add_argument('--use_balanced_sampling', action='store_true', default=True, help='使用平衡采样确保每个批次正负样本平衡')

# === 早停机制参数 ===
parser.add_argument('--early_stopping', action='store_true', default=False, help='启用早停机制防止过拟合')
parser.add_argument('--patience', type=int, default=10, help='早停耐心值，连续多少个epoch验证损失无改善则停止')
parser.add_argument('--min_delta', type=float, default=0.001, help='最小改善阈值，验证损失改善小于此值则不认为有改善')
args = parser.parse_args()

def evaluate_model(model, dataloader, device, num_classes=2):
    """评估模型，带进度条"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_scores = []
    start_time = time.time()
    with torch.no_grad():
        with tqdm(enumerate(dataloader), total=len(dataloader), desc="Evaluating", ncols=100, position=0, leave=True) as tbar:
            for batch_idx, (data, label) in tbar:
                data = data.float().to(device)
                label = label.long().to(device)
                label = label.view(-1)  # 确保标签是一维的
                out = model(data)
                if num_classes == 2:
                    # 二分类，取softmax后正类概率
                    prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                else:
                    # 多分类，取softmax概率
                    prob = torch.softmax(out, dim=1).cpu().numpy()
                pred = torch.argmax(out, dim=1)
                all_predictions.extend(pred.cpu().numpy())
                all_labels.extend(label.cpu().numpy())
                all_scores.extend(prob)
    elapsed = time.time() - start_time
    print(f"评估完成，用时: {elapsed:.1f}s")
    metrics = calculate_metrics(all_labels, all_predictions, np.array(all_scores), num_classes)
    return metrics, np.mean(all_labels == np.array(all_predictions)), np.mean(all_scores)

def train_and_evaluate():
    """训练和评估主函数"""
    print(f"正在加载数据集: {args.data_dir}")
    # 解析训练/评估帧长
    if args.max_frames is not None:
        train_max_frames = args.max_frames
        eval_max_frames = args.max_frames
    else:
        train_max_frames = args.max_frames_train
        eval_max_frames = args.max_frames_eval

    if args.train_list:
        train_dataset = FeederInfant(args.data_dir, train_list=args.train_list, train=True, max_frames=train_max_frames)
        print(f"训练集样本数: {len(train_dataset)}")
        
        # 根据参数选择采样策略
        if args.use_balanced_sampling:
            print("使用平衡批次采样器（导师建议的策略）")
            sampler = BalancedBatchSampler(train_dataset, args.batch_size, shuffle=True)
        else:
            print("使用加权随机采样器（原始策略）")
            # 类别平衡采样
            labels = train_dataset.labels
            class_sample_count = np.array([np.sum(labels == t) for t in np.unique(labels)])
            weight = 1. / class_sample_count
            samples_weight = np.array([weight[t] for t in labels])
            sampler = WeightedRandomSampler(list(map(float, samples_weight.flatten())), len(samples_weight), replacement=True)
    if args.val_list:
        val_dataset = FeederInfant(args.data_dir, test_list=args.val_list, max_frames=eval_max_frames)
        print(f"验证集样本数: {len(val_dataset)}")
    if args.test_list:
        test_dataset = FeederInfant(args.data_dir, test_list=args.test_list, max_frames=eval_max_frames)
        print(f"测试集样本数: {len(test_dataset)}")
    # 计算训练与评估的微批与梯度累积（训练保有效batch，评估只调小微批以防OOM）
    import math
    def heur_micro_bs(T):
        if T >= 5000:
            return 1
        if T >= 3000:
            return 2
        return args.batch_size
    
    # 训练微批和梯度累积设置
    if args.use_balanced_sampling:
        # 平衡采样器使用固定的批次大小，不需要梯度累积
        micro_bs_train = args.batch_size
        accum_steps = 1
        eff_bs = args.batch_size
        print(f"[Info] 平衡采样训练: batch_size={args.batch_size}, 无梯度累积")
    else:
        # 原始微批和梯度累积逻辑（保持向后兼容）
        if args.micro_batch_size is not None and args.micro_batch_size > 0:
            micro_bs_train = min(args.micro_batch_size, args.batch_size)
        else:
            micro_bs_train = min(heur_micro_bs(train_max_frames), args.batch_size)
        accum_steps = args.grad_accum_steps if (args.grad_accum_steps is not None and args.grad_accum_steps > 0) else max(1, math.ceil(args.batch_size / micro_bs_train))
        eff_bs = micro_bs_train * accum_steps
        if eff_bs != args.batch_size:
            print(f"[Info] 训练: micro_batch_size={micro_bs_train}, accum_steps={accum_steps} => 有效batch_size={eff_bs} (目标 {args.batch_size})")
        else:
            print(f"[Info] 训练: micro_batch_size={micro_bs_train}, accum_steps={accum_steps}")
    # 评估微批（与训练独立，按评估帧长调整）
    micro_bs_eval = min(heur_micro_bs(eval_max_frames), args.batch_size)
    if micro_bs_eval != args.batch_size:
        print(f"[Info] 评估: micro_batch_size={micro_bs_eval} (根据评估帧长T={eval_max_frames})")

    if args.train_list and not args.eval_only:
        if args.use_balanced_sampling:
            # 平衡采样器已经处理了批次大小，所以这里使用batch_size=1
            train_dataloader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=args.pin_memory, prefetch_factor=args.prefetch_factor)
        else:
            train_dataloader = DataLoader(train_dataset, batch_size=micro_bs_train, sampler=sampler, num_workers=args.num_workers, drop_last=True, pin_memory=args.pin_memory, prefetch_factor=args.prefetch_factor)
    if args.val_list:
        val_dataloader = DataLoader(val_dataset, batch_size=micro_bs_eval, shuffle=False, num_workers=args.num_workers, pin_memory=args.pin_memory, prefetch_factor=args.prefetch_factor)
    if args.test_list:
        test_dataloader = DataLoader(test_dataset, batch_size=micro_bs_eval, shuffle=False, num_workers=args.num_workers, pin_memory=args.pin_memory, prefetch_factor=args.prefetch_factor)
    graph_obj = InfantSkeleton()
    edges = graph_obj.edge
    num_node = graph_obj.num_node
    model = Model(
        num_class=args.num_class,
        num_point=num_node,
        num_person=1,
        graph='graph.infant_hierarchy.InfantSkeleton',
        graph_args={},
        in_channels=2
    )
    model = model.to(args.device)
    if args.weights and os.path.exists(args.weights):
        print(f"加载模型权重: {args.weights}")
        model.load_state_dict(torch.load(args.weights, map_location=args.device))
    if not args.eval_only and args.train_list:
        print("开始训练...")
        
        # 检查GPU内存
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU总内存: {gpu_memory:.2f}GB")
            if gpu_memory < 4:  # 如果GPU内存小于4GB，建议减小批量大小
                print("警告：GPU内存较小，建议减小批量大小或max_frames参数")
        
        # 训练参数优化
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # 使用命令行参数的学习率
        criterion = torch.nn.CrossEntropyLoss()
        # === 自动兼容所有PyTorch版本的GradScaler初始化 ===
        if _use_amp == 'amp':
            try:
                scaler = GradScaler(device_type='cuda')
            except TypeError:
                scaler = GradScaler()
        else:
            scaler = GradScaler()
        best_val_loss = float('inf')
        best_model_path = os.path.join(args.data_dir, 'best_model.pth')
        
        # === 早停机制变量 ===
        if args.early_stopping:
            patience_counter = 0
            print(f"启用早停机制: patience={args.patience}, min_delta={args.min_delta}")
        
        # 预热GPU（避免使用极大T造成峰值OOM）
        if torch.cuda.is_available():
            try:
                print("预热GPU...")
                warmup_T = 1000 if train_max_frames > 1000 else train_max_frames
                dummy_data = torch.randn(micro_bs_train, 2, warmup_T, 17, 1, device=args.device)
                with torch.no_grad():
                    _ = model(dummy_data)
                del dummy_data
                torch.cuda.empty_cache()
                print_gpu_memory()
            except RuntimeError as e:
                print(f"[Warn] 预热跳过（原因: {e}）")
        
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0
            total_samples = 0
            start_time = time.time()
            
            # 监控GPU使用情况
            if args.monitor_gpu and epoch == 0:
                print_gpu_memory()
                print_system_memory()
            
            with tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f"Epoch {epoch+1}/{args.epochs}", ncols=100, position=0, leave=True) as tbar:
                if args.use_balanced_sampling:
                    # 平衡采样模式：直接训练，无梯度累积
                    for batch_idx, (data, label) in tbar:
                        data = data.float().to(args.device, non_blocking=True)
                        label = label.long().to(args.device, non_blocking=True)
                        label = label.view(-1)  # 保证label是一维，适配CrossEntropyLoss

                        # 前向传播
                        if _use_amp == 'amp':
                            with autocast(device_type='cuda'):
                                out = model(data)
                                loss = criterion(out, label)
                        else:
                            with autocast():
                                out = model(data)
                                loss = criterion(out, label)

                        # 反向传播
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                        total_loss += loss.detach().item() * data.size(0)
                        total_samples += data.size(0)
                        tbar.set_postfix(loss=loss.detach().item())

                        # 定期清理缓存
                        if batch_idx % 100 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                else:
                    # 原始模式：使用梯度累积
                    step_in_accum = 0
                    optimizer.zero_grad(set_to_none=True)
                    for batch_idx, (data, label) in tbar:
                        data = data.float().to(args.device, non_blocking=True)
                        label = label.long().to(args.device, non_blocking=True)
                        label = label.view(-1)  # 保证label是一维，适配CrossEntropyLoss

                        # === 前向与loss（保留未缩放的loss用于日志），再按累积步数缩放反传 ===
                        if _use_amp == 'amp':
                            with autocast(device_type='cuda'):
                                out = model(data)
                                full_loss = criterion(out, label)
                        else:
                            with autocast():
                                out = model(data)
                                full_loss = criterion(out, label)

                        loss = full_loss / accum_steps
                        scaler.scale(loss).backward()
                        step_in_accum += 1

                        do_step = (step_in_accum % accum_steps == 0) or (batch_idx == len(train_dataloader) - 1)
                        if do_step:
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                            step_in_accum = 0

                        total_loss += full_loss.detach().item() * data.size(0)
                        total_samples += data.size(0)
                        tbar.set_postfix(loss=full_loss.detach().item())

                        # 定期清理缓存
                        if batch_idx % 100 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()
            
            avg_loss = total_loss / total_samples if total_samples > 0 else 0
            elapsed = time.time() - start_time
            val_loss = None
            val_acc = None
            if args.val_list:
                model.eval()
                val_total_loss = 0
                val_total_samples = 0
                correct = 0
                total = 0
                with torch.no_grad():
                    for data, label in val_dataloader:
                        data = data.float().to(args.device)
                        label = label.long().to(args.device)
                        label = label.view(-1)
                        out = model(data)
                        loss = criterion(out, label)
                        val_total_loss += loss.item() * data.size(0)
                        val_total_samples += data.size(0)

                        _, predicted = torch.max(out.data, 1)
                        total += label.size(0)
                        correct += (predicted == label).sum().item()
                
                val_loss = val_total_loss / val_total_samples if val_total_samples > 0 else float('inf')
                val_acc = correct / total if total > 0 else 0
                print(f'Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, 用时: {elapsed:.1f}s')
                
                # === 早停机制检查 ===
                if args.early_stopping:
                    if val_loss < best_val_loss - args.min_delta:
                        best_val_loss = val_loss
                        torch.save(model.state_dict(), best_model_path)
                        print(f"保存最佳模型，验证损失: {best_val_loss:.4f}")
                        patience_counter = 0  # 重置耐心计数器
                    else:
                        patience_counter += 1
                        print(f"验证损失无改善，耐心计数器: {patience_counter}/{args.patience}")
                        
                    if patience_counter >= args.patience:
                        print(f"早停触发！连续{args.patience}个epoch验证损失无改善，停止训练")
                        break
                else:
                    # 原始逻辑（无早停）
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save(model.state_dict(), best_model_path)
                        print(f"保存最佳模型，验证损失: {best_val_loss:.4f}")
            else:
                print(f'Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.4f}, 用时: {elapsed:.1f}s')
                if avg_loss < best_val_loss:
                    best_val_loss = avg_loss
                    torch.save(model.state_dict(), best_model_path)
                    print(f"保存最佳模型，损失: {best_val_loss:.4f}")
        print(f"训练完成！最佳模型已保存到: {best_model_path}")
    if args.test_list:
        print("开始评估...")
        metrics, acc, mean_score = evaluate_model(model, test_dataloader, args.device, args.num_class)
        dataset_name = args.dataset_name if args.dataset_name else os.path.basename(args.data_dir.rstrip('/'))
        experiment_name = args.experiment_name if args.experiment_name else "HD-GCN"
        print_metrics(metrics, f"{experiment_name} - {dataset_name}")
        if args.save_results:
            save_metrics_to_csv(metrics, args.save_results, experiment_name, dataset_name)
            print(f"结果已保存到: {args.save_results}")
        return metrics

if __name__ == '__main__':
    train_and_evaluate() 