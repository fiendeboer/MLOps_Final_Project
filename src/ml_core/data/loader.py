import pickle
import torch
from torch.utils.data import DataLoader, random_split, Dataset

# Step 1: Load embeddings and labels from .pkl files
def load_pkl_embeddings(data_path: str, labels_path: str):
    """
    Load embeddings and labels from pickle files.
    Args:
        data_path (str): Path to the embeddings pkl file.
        labels_path (str): Path to the labels pkl file.
    Returns:
        data (dict): Dictionary of embeddings {patient_id: embedding array}.
        labels (dict): Dictionary of labels {patient_id: class label}.
    """
    # Load embeddings (patient_id -> embedding)
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    # Load labels (patient_id -> class label)
    with open(labels_path, "rb") as f:
        labels = pickle.load(f)

    assert set(data.keys()) == set(labels.keys()), "Embedding and label keys do not match!"
    
    return data, labels

# Step 2: Define PyTorch Dataset for patient embeddings
class PatientEmbeddingDataset(Dataset):
    """
    Custom Dataset for patient embeddings and labels.
    """
    def __init__(self, data: dict, labels: dict):
        """
        Args:
            data (dict): Patient embeddings, {patient_id: embedding array}.
            labels (dict): Labels for classification, {patient_id: class label}.
        """
        self.data = data
        self.labels = labels
        self.patient_ids = list(data.keys())  # Ensure matching order

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        """
        Return a single sample (features, label) corresponding to idx.
        """
        patient_id = self.patient_ids[idx]
        embedding = self.data[patient_id]
        label = self.labels[patient_id]  # Multiclass labels (0 to 32)
        return torch.tensor(embedding, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# Step 3: Create DataLoaders for training and validation
def get_dataloaders(data_path: str, labels_path: str, config: dict):
    """
    Create PyTorch DataLoaders for training and validation sets.
    Args:
        data_path (str): Path to embeddings .pkl file.
        labels_path (str): Path to labels .pkl file.
        config (dict): Configuration dictionary.
    Returns:
        train_loader, val_loader: PyTorch DataLoaders.
    """
    print("Loading embeddings and labels...")
    data, labels = load_pkl_embeddings(data_path, labels_path)

    # Wrap data in Dataset
    dataset = PatientEmbeddingDataset(data, labels)

    # Train/validation split
    train_split = config["data"].get("train_split", 0.8)
    train_size = int(len(dataset) * train_split)
    val_size = len(dataset) - train_size
    torch.manual_seed(config["data"]["random_seed"])  # Reproducibility in split
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Dataloaders
    batch_size = config["training"]["batch_size"]
    num_workers = config["data"].get("num_workers", 0)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Training samples: {train_size}, Validation samples: {val_size}")
    return train_loader, val_loader