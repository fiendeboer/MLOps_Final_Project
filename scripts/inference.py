import argparse
import torch
import yaml
import pickle
import numpy as np
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.ml_core.models.mlp import MLP

def load_config():
    config_path = BASE_DIR / "configs" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def extract_features(data_dict):
    """Safely extracts visual and text embeddings from a data dictionary."""
    v = data_dict.get('visual') or data_dict.get('embedding')
    t = data_dict.get('text') or list(data_dict.values())[0]

    if isinstance(v, dict): v = v.get('embedding', list(v.values())[0])
    if isinstance(t, dict): t = t.get('embedding', list(t.values())[0])
    
    return np.array(v), np.array(t)

def main():
    parser = argparse.ArgumentParser(description="Multi-modal TCGA Cancer Classifier Inference")
    parser.add_argument("--file", type=str, help="Path to a .pkl file (single patient or dict of patients).")
    parser.add_argument("--id", type=str, help="Specific Patient ID to look up (within the provided file or internal data).")
    args = parser.parse_args()

    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    cancer_types = [
        "ACC", "BLCA", "BRCA", "CESC", "CHOL", "COAD", "DLBC", "ESCA", 
        "GBM", "HNSC", "KICH", "KIRC", "KIRP", "LAML", "LGG", "LIHC", 
        "LUAD", "LUSC", "MESO", "OV", "PAAD", "PCPG", "PRAD", "READ", 
        "SARC", "SKCM", "STAD", "TGCT", "THCA", "THYM", "UCEC", "UCS", "UVM"
    ] #This is because we converted the labels csv to pkl.

    model = MLP(config).to(device)
    ckpt_path = BASE_DIR / "experiments" / "results" / "checkpoints" / "best_model.pt"
    
    if not ckpt_path.exists():
        print(f"Error: Model checkpoint missing at {ckpt_path}")
        return

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    try:
        if args.file:
            print(f"[*] Loading custom file: {args.file}")
            with open(args.file, "rb") as f:
                raw_data = pickle.load(f)
            
            if args.id:
                if args.id in raw_data:
                    target_data = raw_data[args.id]
                    display_name = f"{args.id} (from {Path(args.file).name})"
                else:
                    print(f"Error: ID '{args.id}' not found in file. IDs available: {list(raw_data.keys())[:5]}")
                    return
            else:
                if 'visual' in raw_data and 'text' in raw_data:
                    target_data = raw_data
                    display_name = Path(args.file).name
                else:
                    first_key = list(raw_data.keys())[0]
                    print(f"[*] No ID provided. Using first entry: {first_key}")
                    target_data = raw_data[first_key]
                    display_name = first_key

            vis_np, txt_np = extract_features(target_data)

        else:
            target_id = args.id
            if not target_id:
                test_list = BASE_DIR / "data" / "tcga_data" / "splits" / "test_patients.txt"
                with open(test_list, "r") as f:
                    target_id = [l.strip() for l in f if l.strip()][87]
                print(f"[*] No input provided. Using default test patient: {target_id}")
            with open(BASE_DIR / config["data"]["visual_path"], "rb") as f: vis_db = pickle.load(f)
            with open(BASE_DIR / config["data"]["text_path"], "rb") as f: txt_db = pickle.load(f)
            
            vis_np, _ = extract_features({'visual': vis_db[target_id]})
            txt_np, _ = extract_features({'text': txt_db[target_id]})
            display_name = target_id
        vis_tensor = torch.as_tensor(vis_np, dtype=torch.float32).unsqueeze(0).to(device)
        txt_tensor = torch.as_tensor(txt_np, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(vis_tensor, txt_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = probs.argmax(dim=1).item()

        print("\n" + "="*40)
        print(f"RESULT FOR: {display_name}")
        print(f"Prediction: {cancer_types[pred_idx]}")
        print(f"Confidence: {probs[0][pred_idx].item():.4%}")
        print("="*40 + "\n")

    except Exception as e:
        print(f"Runtime Error: {e}")

if __name__ == "__main__":
    main()
