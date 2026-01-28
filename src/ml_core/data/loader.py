import pickle
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import train_test_split

def load_pkl_embeddings(visual_path, text_path, labels_path):
    """Loads all three necessary components: Vision, Text, and Labels."""
    with open(visual_path, "rb") as f:
        visual_data = pickle.load(f)
    with open(text_path, "rb") as f:
        text_data = pickle.load(f)
    with open(labels_path, "rb") as f:
        labels = pickle.load(f)
        
    return visual_data, text_data, labels

class PatientEmbeddingDataset(Dataset):
    def __init__(self, visual_data, text_data, labels):
        self.visual_data = visual_data
        self.text_data = text_data
        self.labels = labels
        self.patient_ids = list(labels.keys())

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, index):
        pid = self.patient_ids[index]
        
        vis_entry = self.visual_data[pid]
        if isinstance(vis_entry, dict):
            vis_entry = vis_entry.get('embedding', vis_entry.get('features', list(vis_entry.values())[0]))
        
        txt_entry = self.text_data[pid]
        if isinstance(txt_entry, dict):
            txt_entry = txt_entry.get('embedding', txt_entry.get('features', list(txt_entry.values())[0]))

        vis_vec = torch.tensor(vis_entry, dtype=torch.float32)
        txt_vec = torch.tensor(txt_entry, dtype=torch.float32)
        label = torch.tensor(self.labels[pid], dtype=torch.long)

        return (vis_vec, txt_vec), label

def get_dataloaders(config):
    """Creates loaders with a non-negotiable patient-aware split."""
    data_cfg = config["data"]
    vis, txt, labels = load_pkl_embeddings(
        data_cfg["visual_path"], 
        data_cfg["text_path"], 
        data_cfg["labels_path"]
    )

    all_pids = list(labels.keys())
    
    train_pids, val_pids = train_test_split(
        all_pids, 
        train_size=data_cfg.get("train_split", 0.8),
        random_state=data_cfg.get("random_seed", 42)
    )

    full_dataset = PatientEmbeddingDataset(vis, txt, labels)
    
    train_indices = [all_pids.index(pid) for pid in train_pids]
    val_indices = [all_pids.index(pid) for pid in val_pids]
    
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False
    )

    return train_loader, val_loader