import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def plot_embedding_vector(embedding, title="Embedding vector", save_path=None):
    """Plot a single 512-d embedding as a line graph."""
    emb = np.asarray(embedding).reshape(-1)
    plt.figure(figsize=(14, 4))
    plt.plot(emb, marker="o", markersize=2, linewidth=1)
    plt.title(title)
    plt.xlabel("Dimension")
    plt.ylabel("Value")
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_similarity_heatmap(embeddings, labels=None, save_path=None):
    """Plot cosine similarity heatmap for embeddings (N x D)."""
    e = np.asarray(embeddings)
    # Normalize
    norm = np.linalg.norm(e, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    e_norm = e / norm
    sim = np.dot(e_norm, e_norm.T)

    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(sim, vmin=-1.0, vmax=1.0, cmap="viridis", annot=False)
    ax.set_title("Embedding cosine similarity")
    if labels is not None:
        ax.set_xticks(np.arange(len(labels)) + 0.5)
        ax.set_yticks(np.arange(len(labels)) + 0.5)
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_yticklabels(labels, rotation=0, fontsize=8)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_2d_reduction(embeddings, labels=None, method="tsne", save_path=None, random_state=42):
    """Reduce embeddings to 2D via t-SNE or PCA and plot scatter."""
    e = np.asarray(embeddings)

    if e.ndim != 2 or e.shape[1] < 2:
        raise ValueError("embeddings must be 2D array with shape (n_samples, n_features)")

    if method.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=random_state, init="pca")
    elif method.lower() == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
    else:
        raise ValueError("method must be 'tsne' or 'pca'")

    coords = reducer.fit_transform(e)

    plt.figure(figsize=(8, 6))
    if labels is None:
        plt.scatter(coords[:, 0], coords[:, 1], s=40, alpha=0.8)
    else:
        labels = np.asarray(labels)
        unique = np.unique(labels)
        for li in unique:
            mask = labels == li
            plt.scatter(coords[mask, 0], coords[mask, 1], s=40, alpha=0.8, label=str(li))
        plt.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.title(f"2D {method.upper()} visualization")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    print("visualize.py includes helper functions: plot_embedding_vector, plot_similarity_heatmap, plot_2d_reduction")
