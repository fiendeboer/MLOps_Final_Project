import torch
import yaml
import pickle
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

with open("configs/config.yaml", 'r') as f:
    config = yaml.safe_load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"

cancer_types = [
    "ACC", "BLCA", "BRCA", "CESC", "CHOL", "COAD", "DLBC", "ESCA", 
    "GBM", "HNSC", "KICH", "KIRC", "KIRP", "LAML", "LGG", "LIHC", 
    "LUAD", "LUSC", "MESO", "OV", "PAAD", "PCPG", "PRAD", "READ", 
    "SARC", "SKCM", "STAD", "TGCT", "THCA", "THYM", "UCEC", "UCS", "UVM"
] #This is because we converted the label file to .pkl at the start, which
  #uses indexing now instead of these labels, this is to label it again in the result.

from src.ml_core.models.mlp import MLP
model = MLP(config).to(device)
checkpoint = torch.load("experiments/results/checkpoints/best_model.pt", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

test_patients_path = "data/tcga_data/splits/test_patients.txt"
with open(test_patients_path, "r") as f:
    test_pids = [line.strip() for line in f if line.strip()]
pid_to_test = test_pids[87]
print(f"Testing Patient ID: {pid_to_test}")

def get_inference_data(pid, vis_path, txt_path):
    with open(vis_path, "rb") as f:
        vis_data = pickle.load(f)
    with open(txt_path, "rb") as f:
        txt_data = pickle.load(f)

    vis_v = vis_data[pid]
    if isinstance(vis_v, dict):
        vis_v = vis_v.get('embedding', list(vis_v.values())[0])
        
    txt_v = txt_data[pid]
    if isinstance(txt_v, dict):
        txt_v = txt_v.get('embedding', list(txt_v.values())[0])
    
    vis_tensor = torch.as_tensor(np.array(vis_v), dtype=torch.float32).unsqueeze(0).to(device)
    txt_tensor = torch.as_tensor(np.array(txt_v), dtype=torch.float32).unsqueeze(0).to(device)
    
    return vis_tensor, txt_tensor

try:
    vis_input, txt_input = get_inference_data(
        pid_to_test, 
        config["data"]["visual_path"], 
        config["data"]["text_path"]
    )

    with torch.no_grad():
        logits = model(vis_input, txt_input)
        probs = torch.softmax(logits, dim=1)
        prediction_idx = probs.argmax(dim=1).item()

    print(f"Predicted Cancer: {cancer_types[prediction_idx]}")
    print(f"Confidence: {probs[0][prediction_idx].item():.4f}")

except KeyError as e:
    print(f"Error: Patient {e} found in splits but missing from embedding files.")