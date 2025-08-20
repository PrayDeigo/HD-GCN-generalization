import os
import numpy as np
import csv
from torch.utils.data import Dataset
import random

class FeederInfant(Dataset):
    def __init__(self, data_dir, sample_list=None, max_frames=3000, train_list=None, test_list=None, train=False):
        """
        data_dir: 数据文件夹路径（如 processed_data/RVI_38/）
        sample_list: 可选，指定要加载的样本文件名列表（如划分训练/测试集时用）
        max_frames: 最大时间帧数，超过此长度的样本将被截断
        train_list: 训练集文件列表路径（如 data_splits/RVI_38/train_list.txt）
        test_list: 测试集文件列表路径（如 data_splits/RVI_38/test_list.txt）
        """
        self.data_dir = data_dir
        self.max_frames = max_frames
        self.data_files = []
        self.labels = []
        self.train = train
        
        # 读取labels.csv
        label_path = os.path.join(data_dir, 'labels.csv')
        with open(label_path, 'r') as f:
            reader = csv.DictReader(f)
            all_rows = list(reader)
        
        # 根据参数确定要加载的样本
        if train_list is not None:
            # 从训练集列表文件读取
            with open(train_list, 'r') as f:
                train_files = [line.strip() for line in f.readlines()]
            rows = [row for row in all_rows if row['filename'] in train_files]
        elif test_list is not None:
            # 从测试集列表文件读取
            with open(test_list, 'r') as f:
                test_files = [line.strip() for line in f.readlines()]
            rows = [row for row in all_rows if row['filename'] in test_files]
        elif sample_list is not None:
            # 使用指定的样本列表
            rows = [row for row in all_rows if row['filename'] in sample_list]
        else:
            # 加载所有样本
            rows = all_rows
        
        for row in rows:
            fname = row['filename']
            # 如果有子目录前缀，直接拼接
            full_path = os.path.join(data_dir, fname)
            if os.path.exists(full_path):
                self.data_files.append(full_path)
            else:
                # 没有子目录前缀，自动在所有子目录下查找
                found = False
                for subdir in os.listdir(data_dir):
                    candidate = os.path.join(data_dir, subdir, fname)
                    if os.path.exists(candidate):
                        self.data_files.append(candidate)
                        found = True
                        break
                if not found:
                    print(f"警告：未找到样本文件 {fname}")
            self.labels.append(int(row['label']))
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.data_files)

    def skeleton_augment(self, data):
        # 1. 加高斯噪声
        if random.random() < 0.5:
            data = data + np.random.normal(0, 0.02, data.shape)
        # 2. 随机缩放
        if random.random() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            data = data * scale
        # 3. 随机旋转（Z轴）
        if random.random() < 0.5:
            theta = np.random.uniform(-0.1, 0.1)
            rotation_matrix = np.array([
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta),  np.cos(theta), 0],
                [0, 0, 1]
            ])
            # 检查数据形状是否支持旋转
            if data.shape[0] >= 3 and len(data.shape) == 4 and data.shape[3] == 1:
                for t in range(data.shape[1]):
                    for j in range(data.shape[2]):
                        xyz = data[:3, t, j, 0]
                        data[:3, t, j, 0] = np.dot(rotation_matrix, xyz)
        # 4. 时间反转
        if random.random() < 0.2:
            data = data[:, ::-1, :, :]
        return data

    def __getitem__(self, idx):
        try:
            data = np.load(self.data_files[idx], allow_pickle=True)  # shape: (2, T, 17, 1)
            # print(f"[DEBUG] 加载数据 shape: {data.shape}, 文件: {self.data_files[idx]}")
            # 处理时间维度：截断到指定长度
            T = data.shape[1]
            if T > self.max_frames:
                # 从中间截取
                start = (T - self.max_frames) // 2
                data = data[:, start:start + self.max_frames, :, :]
            elif T < self.max_frames:
                # 如果太短，可以重复最后一帧或填充零
                last_frame = data[:, -1:, :, :]
                padding = np.repeat(last_frame, self.max_frames - T, axis=1)
                data = np.concatenate([data, padding], axis=1)
            label = self.labels[idx]
            if self.train:
                data = self.skeleton_augment(data)
            # 保持原shape (2, T, 17, 1) 不再reshape
            return np.ascontiguousarray(data), np.ascontiguousarray(label)
        except Exception as e:
            print(f"错误：加载文件 {self.data_files[idx]} 时出错: {e}")
            # 返回一个默认的数据结构
            default_data = np.zeros((2, self.max_frames, 17, 1), dtype=np.float32)
            return default_data, self.labels[idx]

    def get_all(self):
        # 一次性加载全部数据
        X = [np.load(f) for f in self.data_files]
        y = self.labels
        return np.stack(X, axis=0), y 