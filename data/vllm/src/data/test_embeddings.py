import pickle

# Path to your embeddings file
file_path = 'data/vllm/src/data/embeddings_18782415.pkl'

try:
    with open(file_path, 'rb') as f:
        # Load the dictionary {pid: embedding_vector}
        data = pickle.load(f)
    
    # Count the keys (PIDs)
    num_pids = len(data)
    
    print(f"File Analysis for: {file_path}")
    print(f"Total Unique PIDs: {num_pids}")
    
    if num_pids == 7544:
        print("✅ The file contains exactly 7544 PIDs.")
    else:
        print(f"❌ The file does not have 7544 PIDs. Difference: {num_pids - 7544}")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
except Exception as e:
    print(f"An error occurred while loading the file: {e}")