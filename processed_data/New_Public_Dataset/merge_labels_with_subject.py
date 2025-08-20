import numpy as np
import csv
import re

id_list = np.load('id_vitpose.npy', allow_pickle=True)
y_list = np.load('y_vitpose.npy')
labels_csv = 'labels_with_subject.csv'

def extract_subject_id(filename):
    m = re.search(r'idxp(\d+)', filename)
    return m.group(1).zfill(4) if m else '0000'

with open(labels_csv, 'w', newline='') as fout:
    writer = csv.writer(fout)
    writer.writerow(['filename', 'label', 'subject_id'])
    for idx, (orig_name, label) in enumerate(zip(id_list, y_list)):
        subject_id = extract_subject_id(orig_name)
        fname = f'sample_{idx:05d}.npy'
        writer.writerow([fname, int(label), subject_id]) 