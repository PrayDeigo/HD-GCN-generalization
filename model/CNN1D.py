import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN1D(nn.Module):
    def __init__(self, input_channels=34, num_classes=1, dropout_rate=0.2):
        """
        1D-CNN模型，基于原论文实现
        input_channels: 输入通道数 (2 * 17 = 34 for skeleton data)
        num_classes: 类别数 (1 for binary classification)
        dropout_rate: dropout率
        """
        super(CNN1D, self).__init__()
        
        # 原论文参数
        kn1, kw1 = 8, 13
        kn2, kw2 = 32, 17  
        kn3, kw3 = 64, 25
        fc1 = 256
        
        # 第一个卷积层
        self.conv1 = nn.Conv1d(input_channels, kn1, kernel_size=kw1, padding=kw1//2)
        self.bn1 = nn.BatchNorm1d(kn1)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # 第二个卷积层
        self.conv2 = nn.Conv1d(kn1, kn2, kernel_size=kw2, padding=kw2//2)
        self.bn2 = nn.BatchNorm1d(kn2)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # 第三个卷积层
        self.conv3 = nn.Conv1d(kn2, kn3, kernel_size=kw3, padding=kw3//2)
        self.bn3 = nn.BatchNorm1d(kn3)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 全连接层
        self.fc1 = nn.Linear(kn3, fc1)
        self.bn_fc1 = nn.BatchNorm1d(fc1)
        self.dropout_fc1 = nn.Dropout(dropout_rate)
        
        # 输出层 (不使用sigmoid，使用BCEWithLogitsLoss)
        self.fc_out = nn.Linear(fc1, num_classes)
        
    def forward(self, x):
        # 输入x shape: (batch_size, 2, T, 17, 1)
        # 需要reshape为 (batch_size, channels, T)
        batch_size = x.shape[0]
        T = x.shape[2]
        
        # Reshape: (batch_size, 2, T, 17, 1) -> (batch_size, 34, T)
        x = x.squeeze(-1)  # 移除最后的维度1
        x = x.permute(0, 1, 3, 2)  # (batch_size, 2, 17, T)
        x = x.reshape(batch_size, -1, T)  # (batch_size, 34, T)
        
        # 第一个卷积块
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)
        
        # 第二个卷积块
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout2(x)
        
        # 第三个卷积块
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout3(x)
        
        # 全局平均池化
        x = self.global_pool(x)  # (batch_size, kn3, 1)
        x = x.squeeze(-1)  # (batch_size, kn3)
        
        # 全连接层
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc1(x)
        
        # 输出层
        x = self.fc_out(x)
        
        return x.squeeze(-1)  # 返回 (batch_size,) 用于二分类

