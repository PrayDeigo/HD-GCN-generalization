import pandas as pd
import numpy as np
import random
import os

df = pd.read_csv('labels_with_subject.csv')
subject_labels = df.groupby('subject_id')['label'].agg(lambda x: round(np.mean(x)))
subject_counts = df.groupby('subject_id').size()
pos_subjects = [sid for sid, label in subject_labels.items() if label == 1]
neg_subjects = [sid for sid, label in subject_labels.items() if label == 0]

random.seed(42)
best_diff = float('inf')
best_val_pos, best_val_neg = None, None

# 多次采样，找到正负样本数最接近的组合
for _ in range(1000):
    val_pos = random.sample(pos_subjects, 1)
    val_neg = random.sample(neg_subjects, 1)
    val_subjects = set(val_pos + val_neg)
    val_samples = df[df['subject_id'].isin(val_subjects)]
    n_pos = (val_samples['label'] == 1).sum()
    n_neg = (val_samples['label'] == 0).sum()
    diff = abs(n_pos - n_neg)
    if diff < best_diff:
        best_diff = diff
        best_val_pos, best_val_neg = val_pos, val_neg
    if best_diff == 0:
        break

val_subjects = set(best_val_pos + best_val_neg)
val_list = df[df['subject_id'].isin(val_subjects)]['filename']
os.makedirs('../../data_splits/fusion', exist_ok=True)
val_list.to_csv('../../data_splits/fusion/val_list.txt', index=False, header=False)
print('已生成 data_splits/fusion/val_list.txt，正负样本数差：', best_diff) 