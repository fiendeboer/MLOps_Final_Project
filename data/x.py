
import pickle
from collections import Counter
import numpy as np

print("="*80)
print("CHECKING TITAN EMBEDDINGS")
print("="*80)

# Load the TITAN embeddings
with open('tcga_titan_embeddings.pkl', 'rb') as f:
    titan_data = pickle.load(f)

print("\nType of titan_data:", type(titan_data))
print(f"Total patients: {len(titan_data)}")

# Check first patient in detail
first_patient_id = list(titan_data.keys())[0]
first_embedding = titan_data[first_patient_id]

print(f"\n{'='*80}")
print("DETAILED EMBEDDING STRUCTURE")
print("="*80)
print(f"First patient ID: {first_patient_id}")
print(f"Type of embedding: {type(first_embedding)}")

# Check if it's a numpy array or list
if isinstance(first_embedding, np.ndarray):
    print(f"Embedding shape: {first_embedding.shape}")
    print(f"Embedding dtype: {first_embedding.dtype}")
    print(f"First 10 values: {first_embedding[:10]}")
elif isinstance(first_embedding, list):
    print(f"Embedding length: {len(first_embedding)}")
    if len(first_embedding) > 0:
        print(f"Type of first element: {type(first_embedding[0])}")
        print(f"First 10 values: {first_embedding[:10]}")
else:
    print(f"Unexpected type: {type(first_embedding)}")
    print(f"Value: {first_embedding}")

# Check a few more patients to confirm consistency
print(f"\n{'='*80}")
print("CHECKING MULTIPLE PATIENTS")
print("="*80)
sample_patients = list(titan_data.keys())[:5]
for pid in sample_patients:
    emb = titan_data[pid]
    if isinstance(emb, np.ndarray):
        print(f"{pid}: shape={emb.shape}, dtype={emb.dtype}")
    elif isinstance(emb, list):
        print(f"{pid}: length={len(emb)}, type={type(emb[0]) if emb else 'empty'}")
    else:
        print(f"{pid}: type={type(emb)}")

# Check if all embeddings have the same dimension
print(f"\n{'='*80}")
print("DIMENSION CONSISTENCY CHECK")
print("="*80)
dimensions = []
for pid, emb in list(titan_data.items())[:100]:  # Check first 100
    if isinstance(emb, np.ndarray):
        dimensions.append(emb.shape)
    elif isinstance(emb, list):
        dimensions.append(len(emb))

if dimensions:
    dim_counts = Counter(dimensions)
    print(f"Dimension distribution (first 100 patients):")
    for dim, count in dim_counts.items():
        print(f"  {dim}: {count} patients")

print(f"\n{'='*80}")
print("CHECKING REPORTS")
print("="*80)

import json

# Load reports
reports = []
with open('tcga_reports.jsonl', 'r') as f:
    for line in f:
        reports.append(json.loads(line))

print(f"Total reports: {len(reports)}")

# Check first report
if reports:
    print("\nFirst report structure:")
    first_report = reports[0]
    print(f"Keys: {list(first_report.keys())}")
    
    for key, value in first_report.items():
        if isinstance(value, str):
            print(f"\n{key}: (length={len(value)} chars)")
            print(f"Preview: {value[:200]}...")
        else:
            print(f"\n{key}: {value}")

# Report statistics
print(f"\n{'='*80}")
print("REPORT STATISTICS")
print("="*80)

report_lengths = []
patient_ids_from_reports = []

for report in reports:
    # Try to find the report text
    text = report.get('report', report.get('text', report.get('content', '')))
    report_lengths.append(len(text))
    
    # Try to find patient ID
    pid = report.get('patient_id', report.get('pid', report.get('case_id', None)))
    if pid:
        patient_ids_from_reports.append(pid)

print(f"Reports found: {len(reports)}")
print(f"Patient IDs found in reports: {len(patient_ids_from_reports)}")
print(f"Min report length: {min(report_lengths)} chars")
print(f"Max report length: {max(report_lengths)} chars")
print(f"Mean report length: {sum(report_lengths)/len(report_lengths):.1f} chars")

# Show a sample report
print(f"\n{'='*80}")
print("SAMPLE REPORT")
print("="*80)
if len(reports) > 0:
    sample = reports[0]
    text_key = 'report' if 'report' in sample else 'text' if 'text' in sample else 'content'
    if text_key in sample:
        print(sample[text_key][:500])

print(f"\n{'='*80}")
print("CHECKING LABELS")
print("="*80)

# Load labels
with open('tcga_patient_to_cancer_type.csv', 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split(',')
print(f"CSV columns: {header}")
print(f"Total rows (excluding header): {len(lines) - 1}")

# Parse and count cancer types
cancer_types = []
patient_ids_from_labels = []

for line in lines[1:]:
    parts = line.strip().split(',')
    if len(parts) >= 2:
        patient_ids_from_labels.append(parts[0])
        cancer_types.append(parts[1])

cancer_type_counts = Counter(cancer_types)
print(f"\nUnique cancer types: {len(cancer_type_counts)}")
print(f"\nTop 10 cancer types:")
for cancer_type, count in cancer_type_counts.most_common(10):
    print(f"  {cancer_type:30s}: {count:4d} patients")

print(f"\n{'='*80}")
print("DATA ALIGNMENT CHECK")
print("="*80)

titan_patients = set(titan_data.keys())
report_patients = set(patient_ids_from_reports)
label_patients = set(patient_ids_from_labels)

print(f"Patients with TITAN embeddings: {len(titan_patients)}")
print(f"Patients with reports: {len(report_patients)}")
print(f"Patients with labels: {len(label_patients)}")

patients_with_all = titan_patients & report_patients & label_patients
print(f"\n✓ Patients with ALL three data types: {len(patients_with_all)}")

if len(patients_with_all) < len(label_patients):
    print(f"⚠ Missing complete data for {len(label_patients) - len(patients_with_all)} patients")

