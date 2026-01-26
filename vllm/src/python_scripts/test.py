import json

file_path = '/home/scur2311/MLOps_Final_Project/tcga_data/tcga_titan_embeddings.pkl'

with open(file_path, 'r', encoding='utf-8') as f:
    for i in enumerate(f):
        if i >= 5:
            break
        print(f"Line {i+1}: {i}")