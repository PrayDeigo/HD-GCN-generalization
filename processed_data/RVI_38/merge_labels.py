import csv

input_csv = 'labels.csv'
output_csv = 'labels_with_subject.csv'

with open(input_csv, 'r') as fin, open(output_csv, 'w', newline='') as fout:
    reader = csv.DictReader(fin)
    writer = csv.writer(fout)
    writer.writerow(['filename', 'label', 'subject_id'])
    for idx, row in enumerate(reader):
        subject_id = f"{idx+1:04d}"
        writer.writerow([row['filename'], row['label'], subject_id]) 