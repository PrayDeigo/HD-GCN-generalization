import os
import numpy as np
import csv

# 升级为17点骨架，包含头部三点

def extract_unified_skeleton_rvi38(data):
    # data: [T, 25, 2]
    unified = np.zeros((data.shape[0], 17, 2))
    unified[:, 0] = data[:, 1]   # 颈
    unified[:, 1] = data[:, 2]   # 右肩
    unified[:, 2] = data[:, 3]   # 右肘
    unified[:, 3] = data[:, 4]   # 右腕
    unified[:, 4] = data[:, 5]   # 左肩
    unified[:, 5] = data[:, 6]   # 左肘
    unified[:, 6] = data[:, 7]   # 左腕
    unified[:, 7] = data[:, 8]   # 右髋
    unified[:, 8] = data[:, 9]   # 右膝
    unified[:, 9] = data[:,10]   # 右踝
    unified[:,10] = data[:,11]   # 左髋
    unified[:,11] = data[:,12]   # 左膝
    unified[:,12] = data[:,13]   # 左踝
    unified[:,13] = (data[:,8] + data[:,11]) / 2  # 髋部中心
    unified[:,14] = data[:, 0]   # 鼻子
    unified[:,15] = data[:,14]   # 左眼
    unified[:,16] = data[:,15]   # 右眼
    return unified

def extract_unified_skeleton_vitpose(data):
    # data: [T, 15, 2]
    unified = np.zeros((data.shape[0], 17, 2))
    neck = (data[:, 4] + data[:, 3]) / 2  # 颈部（两肩中点，右肩4，左肩3）
    unified[:, 0] = neck
    unified[:, 1] = data[:, 4]   # 右肩
    unified[:, 2] = data[:, 6]   # 右肘
    unified[:, 3] = data[:, 8]   # 右腕
    unified[:, 4] = data[:, 3]   # 左肩
    unified[:, 5] = data[:, 5]   # 左肘
    unified[:, 6] = data[:, 7]   # 左腕
    unified[:, 7] = data[:,10]   # 右髋
    unified[:, 8] = data[:,12]   # 右膝
    unified[:, 9] = data[:,14]   # 右踝
    unified[:,10] = data[:,9]    # 左髋
    unified[:,11] = data[:,11]   # 左膝
    unified[:,12] = data[:,13]   # 左踝
    unified[:,13] = (data[:,10] + data[:,9]) / 2  # 髋中点（右髋+左髋）/2
    unified[:,14] = data[:, 0]   # 鼻子
    unified[:,15] = data[:, 2]   # 右眼
    unified[:,16] = data[:, 1]   # 左眼
    return unified

def normalize_skeleton(skel):
    # skel: [T, 17, 2]
    root_idx = 13  # 髋中点
    neck_idx = 0   # 颈部
    skel_normed = np.zeros_like(skel)
    for t in range(skel.shape[0]):
        root = skel[t, root_idx]
        neck = skel[t, neck_idx]
        # 1. 平移：根关节固定
        joints = skel[t] - root
        # 2. 旋转：脊柱对齐y轴
        v = neck - root
        angle = np.arctan2(v[0], v[1])  # 计算与y轴夹角
        rot = np.array([
            [np.cos(-angle), -np.sin(-angle)],
            [np.sin(-angle),  np.cos(-angle)]
        ])
        joints_rot = joints @ rot.T  # [17,2] @ [2,2] -> [17,2]
        skel_normed[t] = joints_rot
    return skel_normed

def save_samples(X, y, out_dir, dataset_type):
    os.makedirs(out_dir, exist_ok=True)
    label_list = []
    for idx, (sample, label) in enumerate(zip(X, y)):
        if dataset_type == 'rvi38':
            unified = extract_unified_skeleton_rvi38(sample)
        else:
            unified = extract_unified_skeleton_vitpose(sample)
        normed = normalize_skeleton(unified)
        # 转为(C, T, V, M)  C=2, T=帧数, V=17, M=1
        arr = np.transpose(normed, (2, 0, 1))  # [2, T, 17]
        arr = arr[..., np.newaxis]  # [2, T, 17, 1]
        fname = f'sample_{idx:05d}.npy'
        np.save(os.path.join(out_dir, fname), arr)
        label_list.append([fname, int(label)])
    # 保存标签csv
    with open(os.path.join(out_dir, 'labels.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'label'])
        writer.writerows(label_list)

if __name__ == '__main__':
    # RVI-38
    X_rvi = np.load('../Cerebral Palsy Prediction with Frequency Attention Informed Graph/code/X_rvi38.npy', allow_pickle=True)
    y_rvi = np.load('../Cerebral Palsy Prediction with Frequency Attention Informed Graph/code/y_rvi38.npy')
    save_samples(X_rvi, y_rvi, './RVI_38', 'rvi38')
    print('RVI-38处理完成')

    # New Public Dataset
    X_vit = np.load('../Deep learning empowered sensor fusion boosts infant movement classification/X_vitpose.npy', allow_pickle=True)
    y_vit = np.load('../Deep learning empowered sensor fusion boosts infant movement classification/y_vitpose.npy')
    save_samples(X_vit, y_vit, './New_Public_Dataset', 'vitpose')
    print('新公开数据集处理完成') 