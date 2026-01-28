import pandas as pd
import pickle

csv_path = 'data/tcga_data/tcga_patient_to_cancer_type.csv'
output_path = 'data/tcga_data/tcga_patients_to_cancer_type.pkl'

df = pd.read_csv(csv_path)

if df['cancer_type'].dtype == 'object':
    df['cancer_type'] = pd.Categorical(df['cancer_type']).codes

data_dict = dict(zip(df['patient_id'], df['cancer_type']))

with open(output_path, 'wb') as f:
    pickle.dump(data_dict, f)

print(f"mapped {len(data_dict)} patients.")
