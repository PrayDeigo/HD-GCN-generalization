import pandas as pd
import os

rvi_csv = '../RVI_38/labels_with_subject.csv'
new_csv = '../New_Public_Dataset/labels_with_subject.csv'
fusion_csv = 'labels_with_subject.csv'

os.makedirs('.', exist_ok=True)

df_rvi = pd.read_csv(rvi_csv)
df_new = pd.read_csv(new_csv)
df_fusion = pd.concat([df_rvi, df_new], ignore_index=True)
df_fusion['subject_id'] = df_fusion['subject_id'].apply(lambda x: f'{int(x):04d}')
df_fusion.to_csv(fusion_csv, index=False)
print(f'已合并并保存到: {fusion_csv}') 