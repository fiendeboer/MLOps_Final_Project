import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm
import pickle

def get_tsne_visualization(model, dataloader, config, device, output_path="cancer_tsne.png"):
    model.eval()
    all_features = []
    all_labels = []

    with open(config["data"]["labels_path"], "rb") as f:
        labels_dict = pickle.load(f)
    
    unique_types = sorted(list(set(labels_dict.values())))
    idx_to_class = {i: name for i, name in enumerate(unique_types)}

    print("Extracting features from the validation set...")
    with torch.no_grad():
        for (vis_emb, txt_emb), targets in tqdm(dataloader):
            vis_emb, txt_emb = vis_emb.to(device), txt_emb.to(device)

            logits = model(vis_emb, txt_emb)
            
            all_features.append(logits.cpu().numpy())
            all_labels.append(targets.numpy())

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    label_names = [idx_to_class[l] for l in labels]

    print("Running manifold learning (t-SNE)...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        n_iter=1000,
        random_state=42,
        init='pca'
    )
    embeds_2d = tsne.fit_transform(features)

    plt.figure(figsize=(15, 10))
    sns.set_style("whitegrid")
    
    scatter = sns.scatterplot(
        x=embeds_2d[:, 0],
        y=embeds_2d[:, 1],
        hue=label_names,
        palette="husl",
        legend="full",
        alpha=0.8,
        edgecolor='w',
        s=60
    )

    plt.title("t-SNE Visualization: Multimodal Latent Space (33 Cancer Types)", fontsize=16)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Cancer Type")
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    print(f"Visualization saved to {output_path}")
    plt.show()