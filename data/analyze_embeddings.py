
import pickle
import pandas as pd
import json
import numpy as np
from collections import Counter

def analyze_titan_embeddings(pkl_path):
    """Analyze TITAN embeddings structure and dimensions"""
    print("="*80)
    print("ANALYZING TITAN EMBEDDINGS")
    print("="*80)

    with open(pkl_path, 'rb') as f:
        titan_data = pickle.load(f)

    total_patients = len(titan_data)
    print(f"\nTotal patients: {total_patients}")

    # Count embeddings per patient
    embeddings_per_patient = {}
    embedding_dimensions = []

    for pid, data in titan_data.items():
        if isinstance(data, dict) and 'embeddings' in data:
            emb_list = data['embeddings']
            num_embeddings = len(emb_list)
            embeddings_per_patient[pid] = num_embeddings

            # Check dimensions
            for emb in emb_list:
                if isinstance(emb, np.ndarray):
                    embedding_dimensions.append(emb.shape[0])

    # Statistics on number of embeddings per patient
    counts = list(embeddings_per_patient.values())
    print(f"\n{'Embeddings per Patient Statistics:':<40}")
    print(f"  Min: {min(counts)}")
    print(f"  Max: {max(counts)}")
    print(f"  Mean: {np.mean(counts):.2f}")
    print(f"  Median: {np.median(counts):.0f}")

    # Distribution
    distribution = Counter(counts)
    print(f"\n{'Distribution:':<40}")
    for num_emb, num_patients in sorted(distribution.items())[:10]:
        pct = (num_patients / total_patients) * 100
        print(f"  {num_emb} embedding(s): {num_patients:>4} patients ({pct:>5.1f}%)")

    if len(distribution) > 10:
        print(f"  ... ({len(distribution) - 10} more unique counts)")

    # Embedding dimensions
    dim_counts = Counter(embedding_dimensions)
    print(f"\n{'Embedding Dimensions:':<40}")
    for dim, count in dim_counts.items():
        print(f"  {dim}-dimensional: {count} embeddings")

    return titan_data, embeddings_per_patient

def analyze_reports(jsonl_path):
    """Analyze report structure"""
    print("\n" + "="*80)
    print("ANALYZING REPORTS")
    print("="*80)

    reports = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            reports.append(json.loads(line))

    print(f"\nTotal reports: {len(reports)}")

    report_lengths = [len(r['report']) for r in reports]
    print(f"\n{'Report Length Statistics (chars):':<40}")
    print(f"  Min: {min(report_lengths)}")
    print(f"  Max: {max(report_lengths)}")
    print(f"  Mean: {np.mean(report_lengths):.1f}")
    print(f"  Median: {np.median(report_lengths):.0f}")

    return {r['pid']: r['report'] for r in reports}

def analyze_labels(csv_path):
    """Analyze label distribution"""
    print("\n" + "="*80)
    print("ANALYZING LABELS")
    print("="*80)

    labels_df = pd.read_csv(csv_path)
    print(f"\nTotal rows: {len(labels_df)}")
    print(f"Unique patients: {labels_df['patient_id'].nunique()}")
    print(f"Unique cancer types: {labels_df['cancer_type'].nunique()}")

    print(f"\n{'Cancer Type Distribution:':<40}")
    type_counts = labels_df['cancer_type'].value_counts()
    for cancer_type, count in type_counts.items():
        pct = (count / len(labels_df)) * 100
        print(f"  {cancer_type:<15} : {count:>4} ({pct:>5.1f}%)")

    return labels_df

def analyze_alignment(titan_data, reports_dict, labels_df):
    """Analyze data alignment across modalities"""
    print("\n" + "="*80)
    print("DATA ALIGNMENT ANALYSIS")
    print("="*80)

    titan_pids = set(titan_data.keys())
    report_pids = set(reports_dict.keys())
    label_pids = set(labels_df['patient_id'].values)

    print(f"\nPatients with TITAN embeddings: {len(titan_pids)}")
    print(f"Patients with reports: {len(report_pids)}")
    print(f"Patients with labels: {len(label_pids)}")

    # Intersection
    all_three = titan_pids & report_pids & label_pids
    print(f"\n✓ Patients with ALL three modalities: {len(all_three)}")

    # Missing data
    missing_embeddings = label_pids - titan_pids
    missing_reports = label_pids - report_pids
    missing_labels = titan_pids - label_pids

    if missing_embeddings:
        print(f"⚠ Patients missing TITAN embeddings: {len(missing_embeddings)}")
    if missing_reports:
        print(f"⚠ Patients missing reports: {len(missing_reports)}")
    if missing_labels:
        print(f"⚠ Patients missing labels: {len(missing_labels)}")

    return all_three

def main():
    # File paths
    PKL_PATH = 'tcga_titan_embeddings.pkl'
    JSONL_PATH = 'tcga_reports.jsonl'
    CSV_PATH = 'tcga_patient_to_cancer_type.csv'

    # Analyze each component
    titan_data, embeddings_per_patient = analyze_titan_embeddings(PKL_PATH)
    reports_dict = analyze_reports(JSONL_PATH)
    labels_df = analyze_labels(CSV_PATH)

    # Check alignment
    valid_pids = analyze_alignment(titan_data, reports_dict, labels_df)

    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    max_embeddings = max(embeddings_per_patient.values())
    patients_multiple = sum(1 for v in embeddings_per_patient.values() if v > 1)

    print(f"\n1. Multiple Embeddings Handling:")
    print(f"   - {patients_multiple} patients have multiple WSI embeddings")
    print(f"   - Maximum embeddings per patient: {max_embeddings}")
    print(f"   - Consider: average pooling, attention mechanism, or use first only")

    print(f"\n2. Patient-Aware Splitting:")
    print(f"   - Use {len(valid_pids)} patients with complete data")
    print(f"   - Split by patient ID (not by embeddings)")
    print(f"   - Recommended: 70% train, 15% val, 15% test")

    print(f"\n3. Next Steps:")
    print(f"   - Create a preprocessing script to extract and align all data")
    print(f"   - Use vLLM to clean reports → create text embeddings")
    print(f"   - Build TCGADataset class combining visual + text embeddings")
    print(f"   - Implement late-fusion MLP model")

if __name__ == "__main__":
    main()


