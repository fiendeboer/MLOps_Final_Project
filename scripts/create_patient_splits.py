
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pickle
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
import os

def create_patient_splits(
    titan_pkl_path='data/tcga_data/tcga_titan_embeddings.pkl',
    labels_csv_path='data/tcga_data/tcga_patient_to_cancer_type.csv',
    reports_jsonl_path='data/tcga_data/tcga_reports.jsonl',
    output_dir='data/tcga_data/splits',
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    random_seed=42
):
    """
    Create stratified train/val/test splits by patient ID

    Args:
        titan_pkl_path: Path to TITAN embeddings
        labels_csv_path: Path to labels CSV
        reports_jsonl_path: Path to reports JSONL
        output_dir: Directory to save split files
        train_ratio: Training set ratio (default 0.70)
        val_ratio: Validation set ratio (default 0.15)
        test_ratio: Test set ratio (default 0.15)
        random_seed: Random seed for reproducibility
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    print("="*80)
    print("CREATING PATIENT-AWARE DATA SPLITS")
    print("="*80)

    # Load TITAN embeddings
    print(f"\nLoading TITAN embeddings from {titan_pkl_path}...")
    with open(titan_pkl_path, 'rb') as f:
        titan_data = pickle.load(f)
    titan_pids = set(titan_data.keys())
    print(f"  Found {len(titan_pids)} patients with TITAN embeddings")

    # Load reports
    print(f"\nLoading reports from {reports_jsonl_path}...")
    report_pids = set()
    with open(reports_jsonl_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            report_pids.add(data['pid'])
    print(f"  Found {len(report_pids)} patients with reports")

    # Load labels
    print(f"\nLoading labels from {labels_csv_path}...")
    labels_df = pd.read_csv(labels_csv_path)
    label_pids = set(labels_df['patient_id'].values)
    print(f"  Found {len(label_pids)} patients with labels")

    # Find patients with all three data types
    valid_pids = titan_pids & report_pids & label_pids
    print(f"\n✓ Patients with ALL modalities: {len(valid_pids)}")

    # Filter labels to valid patients only
    labels_df = labels_df[labels_df['patient_id'].isin(valid_pids)]

    # Get cancer types for stratification
    pid_to_cancer = dict(zip(labels_df['patient_id'], labels_df['cancer_type']))
    valid_pids_list = sorted(list(valid_pids))
    cancer_types = [pid_to_cancer[pid] for pid in valid_pids_list]

    # Check class distribution
    print("\n" + "="*80)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("="*80)
    cancer_counts = Counter(cancer_types)
    print(f"\nTotal classes: {len(cancer_counts)}")
    print(f"\nClass distribution:")
    for cancer_type, count in sorted(cancer_counts.items(), key=lambda x: -x[1])[:10]:
        pct = (count / len(valid_pids_list)) * 100
        print(f"  {cancer_type:<15} : {count:>4} ({pct:>5.1f}%)")
    print(f"  ... (showing top 10)")

    # Warn about small classes
    min_class_size = min(cancer_counts.values())
    min_class = [k for k, v in cancer_counts.items() if v == min_class_size][0]
    print(f"\n⚠ Smallest class: {min_class} with {min_class_size} samples")

    # Calculate minimum samples needed per split
    test_samples = int(min_class_size * test_ratio)
    val_samples = int(min_class_size * val_ratio)
    if test_samples < 1 or val_samples < 1:
        print(f"\n⚠ WARNING: Smallest class may not have samples in all splits!")
        print(f"   Consider using K-fold cross-validation instead")

    # Create stratified splits
    print("\n" + "="*80)
    print("CREATING STRATIFIED SPLITS")
    print("="*80)

    # First split: train vs (val + test)
    train_pids, temp_pids, train_labels, temp_labels = train_test_split(
        valid_pids_list,
        cancer_types,
        test_size=(val_ratio + test_ratio),
        stratify=cancer_types,
        random_state=random_seed
    )

    # Second split: val vs test
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_pids, test_pids, val_labels, test_labels = train_test_split(
        temp_pids,
        temp_labels,
        test_size=relative_test_ratio,
        stratify=temp_labels,
        random_state=random_seed
    )

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_pids)} patients ({len(train_pids)/len(valid_pids_list)*100:.1f}%)")
    print(f"  Val:   {len(val_pids)} patients ({len(val_pids)/len(valid_pids_list)*100:.1f}%)")
    print(f"  Test:  {len(test_pids)} patients ({len(test_pids)/len(valid_pids_list)*100:.1f}%)")

    # Verify no overlap
    assert len(set(train_pids) & set(val_pids)) == 0, "Train-Val overlap!"
    assert len(set(train_pids) & set(test_pids)) == 0, "Train-Test overlap!"
    assert len(set(val_pids) & set(test_pids)) == 0, "Val-Test overlap!"
    print("\n✓ No patient overlap between splits")

    # Check stratification quality
    print("\n" + "="*80)
    print("STRATIFICATION QUALITY CHECK")
    print("="*80)

    train_dist = Counter(train_labels)
    val_dist = Counter(val_labels)
    test_dist = Counter(test_labels)

    print(f"\n{'Cancer Type':<15} {'Train %':<10} {'Val %':<10} {'Test %':<10}")
    print("-" * 50)
    for cancer_type in sorted(cancer_counts.keys())[:10]:
        train_pct = (train_dist.get(cancer_type, 0) / len(train_pids)) * 100
        val_pct = (val_dist.get(cancer_type, 0) / len(val_pids)) * 100
        test_pct = (test_dist.get(cancer_type, 0) / len(test_pids)) * 100
        print(f"{cancer_type:<15} {train_pct:>8.2f}% {val_pct:>9.2f}% {test_pct:>9.2f}%")
    print("... (showing top 10)")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save splits
    splits = {
        'train': train_pids,
        'val': val_pids,
        'test': test_pids,
        'metadata': {
            'total_patients': len(valid_pids_list),
            'num_classes': len(cancer_counts),
            'train_size': len(train_pids),
            'val_size': len(val_pids),
            'test_size': len(test_pids),
            'random_seed': random_seed,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'test_ratio': test_ratio,
            'class_distribution': dict(cancer_counts)
        }
    }

    output_file = os.path.join(output_dir, 'patient_splits.json')
    with open(output_file, 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"\n✓ Splits saved to {output_file}")

    # Also save individual files for convenience
    for split_name, pids in [('train', train_pids), ('val', val_pids), ('test', test_pids)]:
        split_file = os.path.join(output_dir, f'{split_name}_patients.txt')
        with open(split_file, 'w') as f:
            for pid in pids:
                f.write(f"{pid}\n")
        print(f"  - {split_file}")

    # Create class mapping
    class_to_idx = {name: idx for idx, name in enumerate(sorted(cancer_counts.keys()))}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}

    mapping_file = os.path.join(output_dir, 'class_mapping.json')
    with open(mapping_file, 'w') as f:
        json.dump({
            'class_to_idx': class_to_idx,
            'idx_to_class': idx_to_class,
            'num_classes': len(class_to_idx)
        }, f, indent=2)
    print(f"  - {mapping_file}")

    print("\n" + "="*80)
    print("✓ SPLIT CREATION COMPLETE")
    print("="*80)
    print(f"\nNext steps:")
    print(f"  1. Review splits in {output_dir}/")
    print(f"  2. Create prompted reports for vLLM")
    print(f"  3. Run vLLM decoder → encoder pipeline")
    print(f"  4. Implement TCGAMultiModalDataset using these splits")

    return splits

if __name__ == "__main__":
    splits = create_patient_splits()


