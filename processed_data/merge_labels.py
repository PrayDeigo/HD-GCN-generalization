import pandas as pd
import os

# 路径设置
base_dir = os.path.dirname(os.path.abspath(__file__))
label_path1 = os.path.join(base_dir, 'New_Public_Dataset', 'labels.csv')
label_path2 = os.path.join(base_dir, 'RVI_38', 'labels.csv')
output_path = os.path.join(base_dir, 'labels.csv')

# 读取两个标签文件
print(f'正在读取: {label_path1}')
df1 = pd.read_csv(label_path1)
print(f'正在读取: {label_path2}')
df2 = pd.read_csv(label_path2)

# 合并并去重
print('正在合并并去重...')
df = pd.concat([df1, df2]).drop_duplicates(subset=['filename'], keep='first')

# 保存到 processed_data/labels.csv
print(f'保存到: {output_path}')
df.to_csv(output_path, index=False)
print('合并完成！') 