import pickle
import numpy as np

# Replace this with the actual path to your .pkl file
file_path = '/home/scur2311/MLOps_Final_Project/tcga_data/tcga_titan_embeddings.pkl' 

try:
    with open(file_path, 'rb') as f:
        # Load the dictionary: {pid: embedding_vector}
        data = pickle.load(f)

    print(f"Successfully loaded: {file_path}")
    print(f"Total unique Patient IDs (PIDs): {len(data)}")
    print("=" * 40)

    # Dictionaries are not ordered like lines, 
    # but we can take the first 5 items from the iterator
    for i, (pid, embedding) in enumerate(data.items()):
        if i >= 5:
            break
        
        print(f"Entry {i+1}:")
        print(f"  Patient ID (Key): {pid}")
        print(f"  Vector Shape:      {embedding.shape}")
        # Print just the start of the vector to keep the output clean
        print(f"  Sample Values:     {embedding[:3]}...") 
        print("-" * 40)

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")