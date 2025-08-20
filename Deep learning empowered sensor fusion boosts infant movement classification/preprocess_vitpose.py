import os
import numpy as np

data_dir = r"C:/Users/10691/Glasgow lab/HD-GCN-generalization/Deep learning empowered sensor fusion boosts infant movement classification/data_vitpose_kpc_9fold"

# 获取所有9折的训练和测试文件名
def get_all_files(data_dir):
    input_files = []
    label_files = []
    for fold in range(1, 10):
        input_files.append(os.path.join(data_dir, f'input_vitpose_9fold_fold_{fold}_train.txt'))
        input_files.append(os.path.join(data_dir, f'input_vitpose_9fold_fold_{fold}_test.txt'))
        label_files.append(os.path.join(data_dir, f'output_vitpose_9fold_fold_{fold}_train.txt'))
        label_files.append(os.path.join(data_dir, f'output_vitpose_9fold_fold_{fold}_test.txt'))
    return input_files, label_files

# 读取单个输入文件，返回[N, 250, 15, 2]
def load_input_file(path):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data[None, :]
    N = data.shape[0]
    data = data.reshape(N, 250, 15, 2)
    # ViTPose顺序转论文顺序
    mapping = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]
    data = data[:, :, mapping, :]
    return data

# 读取单个标签文件，返回[N,]
def load_label_file(path):
    labels = np.loadtxt(path, dtype=int)
    return labels

if __name__ == '__main__':
    data_dir = r"data_vitpose_kpc_9fold"
    sample_list_dir = r"data/sample_list_vitpose_9fold"
    X_list, y_list, id_list = [], [], []
    for fold in range(1, 10):
        for mode in ["train", "test"]:
            in_f = os.path.join(data_dir, f"input_vitpose_9fold_fold_{fold}_{mode}.txt")
            out_f = os.path.join(data_dir, f"output_vitpose_9fold_fold_{fold}_{mode}.txt")
            sample_list_f = os.path.join(sample_list_dir, f"sample_list_vitpose_9fold_fold_{fold}_{mode}.txt")
            print(f"处理: input_vitpose_9fold_fold_{fold}_{mode}.txt ...")
            X = load_input_file(in_f)
            y = np.loadtxt(out_f)
            # 读取ID
            with open(sample_list_f, 'r') as f:
                ids = [line.strip() for line in f]
            assert len(ids) == X.shape[0], f"ID数与样本数不符: {len(ids)} vs {X.shape[0]}"
            X_list.append(X)
            y_list.append(y)
            id_list.extend(ids)
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    id_arr = np.array(id_list)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"id shape: {id_arr.shape}")
    np.save("X_vitpose.npy", X)
    np.save("y_vitpose.npy", y)
    np.save("id_vitpose.npy", id_arr)
    print("保存完成！") 