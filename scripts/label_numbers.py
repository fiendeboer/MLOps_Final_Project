import pandas as pd
import os

def recover_label_mapping(csv_path, label_col='project_id'):
    """
    Reconstructs the ID-to-Name mapping by mimicking the 
    alphabetical encoding used during PKL creation.
    """
    if not os.path.exists(csv_path):
        return f"Error: CSV file not found at {csv_path}"

    df = pd.read_csv(csv_path)

    unique_names = sorted(df[label_col].unique())

    id_to_name = {i: name for i, name in enumerate(unique_names)}
    
    return id_to_name


CSV_SOURCE = "data/tcga_data/tcga_patient_to_cancer_type.csv" 
COLUMN_NAME = "cancer_type" 

mapping_dict = recover_label_mapping(CSV_SOURCE, COLUMN_NAME)

if isinstance(mapping_dict, dict):
    print(f"{'ID':<5} | {'Cancer Type Name':<15}")
    print("-" * 25)
    for label_id, name in mapping_dict.items():
        print(f"{label_id:<5} | {name:<15}")
else:
    print(mapping_dict)