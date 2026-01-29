import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
import pickle
from tqdm import tqdm

def get_umap_visualization(model, dataloader, config, device, output_path="cancer_umap.png"):
    model.eval()
    all_features = []
    all_labels = []

    with open(config["data"]["labels_path"], "rb") as f:
        labels_dict = pickle.load(f)
    unique_types = sorted(list(set(labels_dict.values())))
    idx_to_class = {i: name for i, name in enumerate(unique_types)}

    print("Extracting features for UMAP...")
    with torch.no_grad():
        for (vis_emb, txt_emb), targets in tqdm(dataloader):
            vis_emb, txt_emb = vis_emb.to(device), txt_emb.to(device)

            logits = model(vis_emb, txt_emb)
            
            all_features.append(logits.cpu().numpy())
            all_labels.append(targets.numpy())

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    label_names = [idx_to_class[l] for l in labels]

    print("Computing UMAP embedding...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2, 
        random_state=42
    )
    embedding = reducer.fit_transform(features)

    plt.figure(figsize=(15, 10))
    sns.set_style("white")
    
    sns.scatterplot(
        x=embedding[:, 0],
        y=embedding[:, 1],
        hue=label_names,
        palette="Spectral",
        s=50,
        alpha=0.8,
        edgecolor='none'
    )

    plt.title("UMAP Projection: Multimodal Cancer Signatures", fontsize=16)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Cancer Type", ncol=2)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    print(f"UMAP plot saved to: {output_path}")
    plt.show()