import os
import csv
import hashlib
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
import numpy as np

DATA_ROOT = os.path.join("processed_data", "New_Public_Dataset")
LABELS_CSV = os.path.join(DATA_ROOT, "labels_with_subject.csv")
OUT_DIR = os.path.join("data_splits", "New_Public_Dataset", "9fold_subject_strict")
NUM_FOLDS = 9
SEED = 42


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata() -> List[Tuple[str, int, str]]:
    rows = []
    with open(LABELS_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["filename"].strip(), int(row["label"]), row["subject_id"].strip()))
    return rows


def build_dedup_index(rows: List[Tuple[str, int, str]]) -> Tuple[List[Tuple[str, int, str]], Dict[str, str]]:
    # Return deduped rows and map duplicate->representative
    hash_to_rep: Dict[str, str] = {}
    dup_map: Dict[str, str] = {}
    deduped: List[Tuple[str, int, str]] = []

    for fname, label, subj in rows:
        fpath = os.path.join(DATA_ROOT, fname)
        if not os.path.exists(fpath):
            continue
        digest = sha256_file(fpath)
        if digest not in hash_to_rep:
            hash_to_rep[digest] = fname
            deduped.append((fname, label, subj))
        else:
            dup_map[fname] = hash_to_rep[digest]
    return deduped, dup_map


def aggregate_subjects(rows: List[Tuple[str, int, str]]) -> Dict[str, Dict]:
    subj_map: Dict[str, Dict] = {}
    for fname, label, subj in rows:
        if subj not in subj_map:
            subj_map[subj] = {"files": [], "labels": []}
        subj_map[subj]["files"].append(fname)
        subj_map[subj]["labels"].append(label)
    return subj_map


def majority_label(labels: List[int]) -> int:
    cnt = Counter(labels)
    if not cnt:
        return 0
    return cnt.most_common(1)[0][0]


def stratified_subject_kfold(subj_map: Dict[str, Dict], k: int, seed: int) -> List[List[str]]:
    rng = np.random.RandomState(seed)
    subjects = list(subj_map.keys())
    subj_label = {s: majority_label(subj_map[s]["labels"]) for s in subjects}
    rng.shuffle(subjects)

    folds: List[List[str]] = [[] for _ in range(k)]
    label_set = sorted(set(subj_label.values()))
    label_to_idx = {l: i for i, l in enumerate(label_set)}
    fold_label_counts = np.zeros((k, len(label_set)), dtype=int)

    for s in subjects:
        lidx = label_to_idx[subj_label[s]]
        label_counts = fold_label_counts[:, lidx]
        min_val = label_counts.min()
        candidate_folds = np.where(label_counts == min_val)[0]
        total_counts = fold_label_counts.sum(axis=1)
        min_total = total_counts[candidate_folds].min()
        candidate_folds = candidate_folds[total_counts[candidate_folds] == min_total]
        idx = candidate_folds[rng.randint(0, len(candidate_folds))]
        folds[idx].append(s)
        fold_label_counts[idx, lidx] += 1

    return folds


def write_list(path: str, items: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(it + "\n")


def pick_val_subjects(train_subjects: List[str], subj_map: Dict[str, Dict], subj_label: Dict[str, int], target_val_files: int, seed: int) -> List[str]:
    rng = np.random.RandomState(seed)
    # shuffle for randomness
    cand = train_subjects.copy()
    rng.shuffle(cand)
    # track per-label counts to keep rough balance
    labels = sorted(set(subj_label[s] for s in cand))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    label_counts = np.zeros(len(labels), dtype=int)

    val_subjects: List[str] = []
    total_files = 0
    for s in cand:
        lidx = label_to_idx[subj_label[s]]
        # greedy: prefer subjects of labels currently under-represented
        min_val = label_counts.min()
        if label_counts[lidx] > min_val + 1:
            continue
        val_subjects.append(s)
        label_counts[lidx] += 1
        total_files += len(subj_map[s]["files"])
        if total_files >= target_val_files:
            break
    # if still not enough due to balancing constraint, top up
    if total_files < target_val_files:
        for s in cand:
            if s in val_subjects:
                continue
            val_subjects.append(s)
            total_files += len(subj_map[s]["files"])
            if total_files >= target_val_files:
                break
    return val_subjects


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading metadata ...")
    rows = load_metadata()
    print(f"Loaded {len(rows)} labeled samples.")

    print("Computing content hashes for deduplication ...")
    dedup_rows, dup_map = build_dedup_index(rows)
    print(f"After deduplication: {len(dedup_rows)} unique samples. Removed {len(dup_map)} duplicates.")

    subj_map = aggregate_subjects(dedup_rows)
    print(f"Found {len(subj_map)} subjects.")

    print("Building subject-strict stratified 9-fold splits ...")
    folds = stratified_subject_kfold(subj_map, NUM_FOLDS, SEED)

    rng = np.random.RandomState(SEED)

    # precompute subject majority labels
    subj_label = {s: majority_label(subj_map[s]["labels"]) for s in subj_map.keys()}

    for fold_idx in range(NUM_FOLDS):
        test_subjects = set(folds[fold_idx])
        train_subjects = set()
        for j in range(NUM_FOLDS):
            if j != fold_idx:
                train_subjects.update(folds[j])

        train_subjects = sorted(list(train_subjects))

        # gather files by subjects
        all_train_files: List[str] = []
        for s in train_subjects:
            all_train_files.extend(subj_map[s]["files"])
        target_val_files = max(1, len(all_train_files) // 8)

        # pick validation subjects from training subjects (subject-level split)
        val_subjects = pick_val_subjects(train_subjects, subj_map, subj_label, target_val_files, seed=SEED + fold_idx)
        val_subjects_set = set(val_subjects)
        train_subjects_final = [s for s in train_subjects if s not in val_subjects_set]

        # collect files
        train_files: List[str] = []
        val_files: List[str] = []
        test_files: List[str] = []
        for s in train_subjects_final:
            train_files.extend(subj_map[s]["files"])
        for s in val_subjects:
            val_files.extend(subj_map[s]["files"])
        for s in test_subjects:
            test_files.extend(subj_map[s]["files"])

        # fixed randomization on train files (store indices)
        idx_list = rng.permutation(len(train_files)).tolist()
        rand_out = os.path.join(OUT_DIR, f"random_indices_train_fold_{fold_idx+1}.txt")
        write_list(rand_out, [str(i) for i in idx_list])
        train_files_reordered = [train_files[i] for i in idx_list]

        # write lists
        write_list(os.path.join(OUT_DIR, f"train_list_fold_{fold_idx+1}.txt"), train_files_reordered)
        write_list(os.path.join(OUT_DIR, f"val_list_fold_{fold_idx+1}.txt"), val_files)
        write_list(os.path.join(OUT_DIR, f"test_list_fold_{fold_idx+1}.txt"), test_files)

        print(f"Fold {fold_idx+1}: train={len(train_files_reordered)}, val={len(val_files)}, test={len(test_files)}")

    print(f"Done. Subject-strict 9-fold written to {OUT_DIR}")


if __name__ == "__main__":
    main()