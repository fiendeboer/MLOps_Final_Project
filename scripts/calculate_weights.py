import pickle
import yaml
import json
import torch
from collections import Counter

def get_class_weights():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    labels_path = config["data"]["labels_path"]
    with open(labels_path, "rb") as f:
        labels_dict = pickle.load(f)
        
    split_path = config["data"].get("split_path", "patient_splits.json")
    with open(split_path, "r") as f:
        splits = json.load(f)
    
    train_pids = splits["train"]
    train_labels = [labels_dict[pid] for pid in train_pids if pid in labels_dict]
    counts = Counter(train_labels)
    
    num_classes = 33
    weights = torch.zeros(num_classes)
    
    print("--- Class Distribution ---")
    for i in range(num_classes):
        num_samples = counts.get(i, 0)
        print(f"Class {i:2d}: {num_samples:4d} samples")
        
        if num_samples > 0:
            weights[i] = 1.0 / num_samples
        else:
            weights[i] = 0.0 

    if weights.sum() > 0:
        weights = (weights / weights.sum()) * num_classes
        
    print("\n--- Final Weight Tensor ---")
    print(weights)
    return weights

if __name__ == "__main__":
    get_class_weights()