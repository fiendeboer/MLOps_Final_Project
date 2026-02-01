import sys
import pickle
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

if not hasattr(np, "_core"):
    sys.modules['numpy._core'] = np
    sys.modules['numpy._core.numeric'] = np.core.numeric
    sys.modules['numpy._core.multiarray'] = np.core.multiarray

def load_pkl_embeddings(visual_path, text_path, labels_path):
    with open(visual_path, "rb") as f:
        visual_data = pickle.load(f)
    with open(text_path, "rb") as f:
        text_data = pickle.load(f)
    with open(labels_path, "rb") as f:
        labels = pickle.load(f)
    return visual_data, text_data, labels

class PatientEmbeddingDataset(Dataset):
    def __init__(self, visual_data, text_data, labels, pids):
        self.patient_ids = pids
        self.visual_data = visual_data
        self.text_data = text_data
        self.labels = labels

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, index):
        pid = self.patient_ids[index]
        
        vis_v = self.visual_data[pid]
        if isinstance(vis_v, dict):
            vis_v = vis_v.get('embedding', list(vis_v.values())[0])
        vis_v = np.asarray(vis_v, dtype=np.float32)

        txt_v = self.text_data[pid]
        if isinstance(txt_v, dict):
            txt_v = txt_v.get('embedding', list(txt_v.values())[0])
        txt_v = np.asarray(txt_v, dtype=np.float32)

        vis_tensor = torch.from_numpy(vis_v)
        txt_tensor = torch.from_numpy(txt_v)
        label_tensor = torch.as_tensor(self.labels[pid], dtype=torch.long)

        return (vis_tensor, txt_tensor), label_tensor
        
def get_dataloaders(config):
    """Creates loaders using the fixed patient splits provided in the JSON file."""
    data_cfg = config["data"]
    
    vis, txt, labels = load_pkl_embeddings(
        data_cfg["visual_path"], 
        data_cfg["text_path"], 
        data_cfg["labels_path"]
    )

    with open(data_cfg.get("split_path", "patient_splits.json"), "r") as f:
        splits = json.load(f)
    
    all_available_ids = set(vis.keys()) & set(txt.keys()) & set(labels.keys())
    
    train_pids = [pid for pid in splits["train"] if pid in all_available_ids]
    val_pids = [pid for pid in splits["val"] if pid in all_available_ids]
    
    print(f"[DATA] Final Split: Train={len(train_pids)}, Val={len(val_pids)}")

    train_dataset = PatientEmbeddingDataset(vis, txt, labels, train_pids)
    val_dataset = PatientEmbeddingDataset(vis, txt, labels, val_pids)

    num_workers = config["training"].get("num_workers", 1)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
    )

    return train_loader, val_loader
