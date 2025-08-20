import os
import glob
import json
import numpy as np
from scipy.io import loadmat

# 数据路径配置
JSON_DIR = r"C:/Users/10691/Glasgow lab/HD-GCN-main2/Cerebral Palsy Prediction with Frequency Attention Informed Graph/data/00_25J_RVI_38_Full/25J_RVI38_Full_Processed"
LABEL_PATH = r"C:/Users/10691/Glasgow lab/HD-GCN-main2/Cerebral Palsy Prediction with Frequency Attention Informed Graph/data/00_25J_RVI_38_Full/RVI_38_labels.mat"
SAVE_X = 'X_rvi38.npy'
SAVE_Y = 'y_rvi38.npy'

# 1. 扫描所有JSON文件，按样本编号分组
def parse_filename(filename):
    # 假设文件名格式为 RVI_38_XXXX_YYYYYYYYYYYY_keypoints.json
    base = os.path.basename(filename)
    parts = base.split('_')
    sample_id = parts[2]  # XXXX
    frame_id = parts[3]   # YYYYYYYYYYYY
    return sample_id, frame_id

def load_all_json(json_dir):
    file_dict = {}
    for file in glob.glob(os.path.join(json_dir, 'RVI_38_*.json')):
        sample_id, frame_id = parse_filename(file)
        if sample_id not in file_dict:
            file_dict[sample_id] = []
        file_dict[sample_id].append((frame_id, file))
    # 按帧编号排序
    for k in file_dict:
        file_dict[k].sort(key=lambda x: x[0])
    return file_dict

# 2. 读取每个样本的所有帧，拼接为动作序列
def load_sample_sequence(file_list):
    frames = []
    for _, file in file_list:
        with open(file, 'r') as f:
            data = json.load(f)
            keypoints = data['people'][0]['pose_keypoints_2d']
            # 25个点，每点3个值(x, y, c)
            keypoints = np.array(keypoints).reshape(-1, 3)[:, :2]  # 只取x, y
            frames.append(keypoints)
    return np.stack(frames, axis=0)  # [帧数, 25, 2]

# 3. 读取标签
def load_labels(label_path):
    mat = loadmat(label_path)
    # 假设标签变量名为labels或类似
    for k in mat:
        if not k.startswith('__'):
            labels = mat[k]
            break
    # labels应为一维或二维数组，需根据实际结构调整
    labels = np.squeeze(labels)
    return labels

if __name__ == '__main__':
    print('扫描JSON文件...')
    file_dict = load_all_json(JSON_DIR)
    print(f'共找到{len(file_dict)}个样本')

    X = []
    sample_ids = sorted(file_dict.keys())
    for sid in sample_ids:
        print(f'处理样本 {sid} ...')
        seq = load_sample_sequence(file_dict[sid])
        X.append(seq)
    X = np.array(X, dtype=object)  # 不同样本帧数可能不同
    print('X shape:', X.shape)

    print('读取标签...')
    y = load_labels(LABEL_PATH)
    print('y shape:', y.shape)

    print('保存数据...')
    np.save(SAVE_X, X)
    np.save(SAVE_Y, y)
    print('预处理完成！') 