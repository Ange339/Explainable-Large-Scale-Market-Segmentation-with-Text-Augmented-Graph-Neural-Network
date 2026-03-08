import numpy as np
import pandas as pd
import polars as pl

from umap import UMAP
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import time 
from loader import DataLoader
import logging
from mpl_toolkits.mplot3d import Axes3D
import torch
from matplotlib.colors import ListedColormap, LogNorm
from sklearn.metrics.pairwise import cosine_similarity

from adjustText import adjust_text

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")


OUT_DIR = './Exp2_Clustering/DimRedPlots'  # Directory to save results
N_NEIGHBORS = 10
MIN_DIST = 0.05
NUM_COMPONENTS = 2

DOPCA = False  # Set to True to use PCA instead of UMAP

DATA_DIR = "/home/3121346/thesis/data_sample"
DATA_DIR = "/home/3121346/thesis/data"

book_path = DATA_DIR + "/books_filtered.parquet"
id_map_path = DATA_DIR + "/id_map.csv"


EmbeddingModelPath = "/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/latent_embeddings_20260129_234258.pt"
# EmbeddingModelPath = "/home/3121346/thesis/graph_neural_network/output_sample/node2vec_embedding_20260130_195951.pt"
EmbeddingModelPath = "/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/latent_embeddings_20260201_223303.pt" # Full train
EmbeddingModelPath = "/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/full_embedding3.pt" # Full train

# ItemBertTopicInfoPath = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/Results/Model_1_book_topic_info_20260214_153524.csv"
# ItemBertTopicInfoPath = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/Model_1_book_topic_info_20260215_211357.csv"
ItemBertTopicInfoPath = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/FULL_book_topic_info_20260218_214815.csv"
ItemBertTopicInfoPath = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/FULL_book_topic_info_20260218_220335.csv"
# ItemClusters = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/Results/Model_1_book_topic_assignments_20260214_153524.csv"
# ItemClusters = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/Model_1_book_topic_assignments_20260215_211357.csv"
ItemClusters = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/FULL_book_topic_assignments_20260218_214815.csv"
ItemClusters = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/FULL_book_topic_assignments_20260218_220334.csv"

ItemBertTopicInfoDf = pl.read_csv(ItemBertTopicInfoPath).sort('Topic')
itemBertTopic = ItemBertTopicInfoDf['Name'].to_numpy()

ItemClustersDf = pl.read_csv(ItemClusters).sort('id')
item_topics = ItemClustersDf['topic'].to_numpy()

logger.info(f"Processing with embedding model at {EmbeddingModelPath}")
logger.info("Loading embeddings...")
Loader = DataLoader(
    embedding_model=EmbeddingModelPath,
    review_path="",
    description_path="",
    id_map = id_map_path,
    edge_list_path="",
)
user_embeddings_orig, item_embeddings_orig = Loader.load_embedding()
id_map = Loader.load_id_map()
logger.info("Embeddings loaded.")
logger.info(f"User embeddings shape: {user_embeddings_orig.shape}")
logger.info(f"Item embeddings shape: {item_embeddings_orig.shape}")

logger.info(f"Applying UMAP to reduce to {NUM_COMPONENTS} dimensions...")
umap = UMAP(n_components=NUM_COMPONENTS, n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, random_state=42)
item_embeddings_2d = umap.fit_transform(item_embeddings_orig)
logger.info("Dimensionality reduction completed.")


def annotate_cluster_centroids(ax, emb_2d, labels, label_names=None, skip_labels=(-1,), top_k=None, colors=None):
    """
    Annotate cluster/topic names at centroid positions.

    ax: matplotlib axis
    emb_2d: (N,2) array
    labels: (N,) array of ints
    label_names: dict {label: "name"}; if None uses "Topic <label>"
    skip_labels: labels to ignore (e.g. (-1,) for HDBSCAN outliers)
    top_k: if not None, annotate only top_k largest clusters
    colors: list of colors for each topic
    """
    labels = np.asarray(labels)
    unique = [l for l in np.unique(labels) if l not in skip_labels]

    # optionally keep only largest clusters
    if top_k is not None and len(unique) > top_k:
        sizes = {l: int(np.sum(labels == l)) for l in unique}
        unique = sorted(unique, key=lambda l: sizes[l], reverse=True)[:top_k]

    texts = []
    for l in unique:
        mask = labels == l
        if mask.sum() == 0:
            continue
        centroid = np.median(emb_2d[mask], axis=0)

        text = label_names.get(l) if isinstance(label_names, dict) else ""

        t = ax.text(
                centroid[0], centroid[1], text,
                fontsize=10, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=colors[l], ec="black", alpha=0.75)
            )
        texts.append(t)

    adjust_text(
        texts,
        ax=ax,
        expand_points=(1.0, 1.0),
        expand_text=(1.0, 1.0),
    )

def add_topic_legend(ax, topics, topic_names, cmap_name="tab20", skip_labels=(-1,), max_items=None, colors=None):
    """
    Add a categorical legend mapping topic id -> topic name.
    """
    topics = np.asarray(topics)
    unique_topics = [t for t in np.unique(topics) if t not in skip_labels]

    # Optionally keep only largest clusters
    if max_items is not None and len(unique_topics) > max_items:
        sizes = {t: int((topics == t).sum()) for t in unique_topics}
        unique_topics = sorted(unique_topics, key=lambda t: sizes[t], reverse=True)[:max_items]

    cmap = plt.get_cmap(cmap_name, len(unique_topics))
    handles = []

    for i, t in enumerate(unique_topics):
        label = topic_names.get(t, f"Topic {t}")
        if colors is not None and t < len(colors):
            color = colors[t]
            cmapclr = ListedColormap([color])(0)
        else:
            cmapclr = cmap(i)
        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                linestyle="",
                markersize=6,
                markerfacecolor=cmapclr,
                markeredgecolor="black",
                label=label
            )
        )

    ax.legend(
        handles=handles,
        # title="Topics",
        loc="upper left",
        fontsize=8,
        # title_fontsize=9,
        frameon=True,
        borderpad=0.6,
        labelspacing=0.5
    )

def add_book_titles(ax, book_path,item_embeddings_2d, item_topics, N_BOOKS=3, ItemClustersDf=None, colors=None):
    """
    Add book titles to the 2D plot.
    """
    book_df = pl.read_parquet(book_path)
    book_df = book_df.select(['book_id', 'genre', 'book_name', 'degree'])
    book_df = book_df.with_columns(pl.col('book_id').cast(pl.String))
    book_df = book_df.rename({"genre": "genre_id"})

    id_map = pl.read_csv(id_map_path)
    book_id = id_map.filter(pl.col('type') == 'book').drop('type').rename({'id': 'book_id', 'new_id': 'mapped_book_id'})
    book_id = book_id.with_columns(pl.col('mapped_book_id').cast(pl.String))
    ItemClustersDf = ItemClustersDf.rename({'id': 'mapped_book_id'})
    ItemClustersDf = ItemClustersDf.with_columns(pl.col('mapped_book_id').cast(pl.String))

    book_metadata = book_id.join(book_df, on='book_id')
    book_metadata = book_metadata.join(ItemClustersDf, on='mapped_book_id')
    
    popular_books = book_metadata.sort('degree', descending=True
                    ).group_by('topic').head(1)

    centroids_id = []
    ids = book_metadata['mapped_book_id'].to_numpy()

    for topic in np.unique(item_topics):
        embeddings = item_embeddings_2d[item_topics == topic]
        mapped_ids = ids[item_topics == topic]
        centroid = np.mean(embeddings, axis=0)

        # Compute cosine similarities
        sims = cosine_similarity(embeddings, centroid.reshape(1, -1)).flatten()

        # Get most central embedding index
        central_index = np.argmax(sims)
        retrieved_id = mapped_ids[central_index]
        centroids_id.append(str(retrieved_id))

    centroids_df = book_metadata.filter(pl.col('mapped_book_id').is_in(centroids_id))


    popular_bools = popular_books.select(['mapped_book_id', 'book_name', "topic"]).to_numpy().tolist()
    centroid_bools = centroids_df.select(['mapped_book_id', 'book_name', "topic"]).to_numpy().tolist()

    # all_books = popular_bools + centroid_bools
    all_books = centroid_bools
    for id, title, topic in all_books:
        id = int(id)
        title_tokens = title.split()
        if len(title_tokens) > 7:
            title = " ".join(title_tokens[:6]) + "..."
        title = "T"+str(topic)+" "+title
        logger.info(f"Annotating book '{title}' (ID: {id}, Topic: {topic}) on the plot")
        if 0 <= id < len(item_embeddings_2d): 
            x = item_embeddings_2d[id, 0]
            y = item_embeddings_2d[id, 1]
            ## hard code position adjustments for better visualization
            if topic == 13:
                y =  y - 0.2
            elif topic == 5:
                y =  y - 0.2

            ax.text(
                x, y, title,
                fontsize=8, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=colors[topic], ec="black", alpha=0.75)
            )


def plot_degree_heatmap(item_embeddings_2d, book_path, cmap_name="Reds", ItemClustersDf=None):
    """
    Plot a heatmap of item degrees over the 2D embedding space.
    """
    book_df = pl.read_parquet(book_path)
    book_df = book_df.select(['book_id', 'genre', 'book_name', 'degree'])
    book_df = book_df.with_columns(pl.col('book_id').cast(pl.String))
    book_df = book_df.rename({"genre": "genre_id"})

    id_map = pl.read_csv(id_map_path)
    book_id = id_map.filter(pl.col('type') == 'book').drop('type').rename({'id': 'book_id', 'new_id': 'mapped_book_id'})
    book_id = book_id.with_columns(pl.col('mapped_book_id').cast(pl.String))
    ItemClustersDf = ItemClustersDf.rename({'id': 'mapped_book_id'})
    ItemClustersDf = ItemClustersDf.with_columns(pl.col('mapped_book_id').cast(pl.String))

    book_metadata = book_id.join(book_df, on='book_id')
    book_metadata = book_metadata.join(ItemClustersDf, on='mapped_book_id')
    degrees = book_metadata['degree'].to_numpy()

    plt.figure(figsize=(6, 6))
    sc = plt.scatter(item_embeddings_2d[:, 0], item_embeddings_2d[:, 1], c=degrees, s=5, norm=LogNorm(), alpha=0.7, cmap=cmap_name)
    plt.colorbar(sc, label="Item Degree (log scale)")
    plt.title("Heatmap of Item Degrees in 2D Embedding Space")
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/item_degree_heatmap_2d_nn_{N_NEIGHBORS}_md_{MIN_DIST}_{time.strftime("%Y%m%d_%H%M%S")}.png')
    logger.info(f"Degree heatmap saved to {OUT_DIR}.")

    ### Print also the concentration of degrees for item 18 and 19 clusters
    total_degrees = degrees.sum()
    for topic in [18, 19]:
        topic_mask = item_topics == topic
        topic_degrees = degrees[topic_mask]
        if len(topic_degrees) > 0:
            topic_total = topic_degrees.sum()
            percentage = (topic_total / total_degrees * 100) if total_degrees > 0 else 0
            logger.info(f"Topic {topic}: {topic_total} degrees ({percentage:.2f}% of total)")

if NUM_COMPONENTS == 2:

    plt.figure(figsize=(12,12))
    cmap = plt.get_cmap("tab20", len(np.unique(item_topics)))
    colors = [cmap(i) for i in range(len(np.unique(item_topics)))]
    plt.scatter(item_embeddings_2d[:, 0], item_embeddings_2d[:, 1], c=item_topics, s=3, alpha=0.5, cmap=cmap)
    annotate_cluster_centroids(plt.gca(), item_embeddings_2d, item_topics, label_names=dict(enumerate(itemBertTopic)), colors=colors)
    # add_topic_legend(plt.gca(), item_topics, topic_names=dict(enumerate(itemBertTopic)), colors=colors)
    # add_book_titles(plt.gca(), book_path, item_embeddings_2d, item_topics, N_BOOKS=3, ItemClustersDf=ItemClustersDf, colors=colors)
    plt.title(f'2D Item Embeddings with Topics')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/clustered_item_embeddings_2d_nn_{N_NEIGHBORS}_md_{MIN_DIST}_{time.strftime("%Y%m%d_%H%M%S")}.png')
    logger.info(f"2D embedding plots saved to {OUT_DIR}.")

    ### Plot also the degree heatmap for items
    plot_degree_heatmap(item_embeddings_2d, book_path, cmap_name="Reds", ItemClustersDf=ItemClustersDf)


    logger.info(f"2D full embedding plot saved to {OUT_DIR}.")


elif NUM_COMPONENTS == 3:

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(user_embeddings_2d[:, 0], user_embeddings_2d[:, 1], user_embeddings_2d[:, 2], c=user_topics, s=1, alpha=0.5, cmap='tab10')
    ax1.set_title(f'User Embeddings Reduced to 3D with UMAP')

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(item_embeddings_2d[:, 0], item_embeddings_2d[:, 1], item_embeddings_2d[:, 2], c=item_topics, s=1, alpha=0.5, cmap='tab10')
    ax2.set_title(f'Item Embeddings Reduced to 3D with UMAP')

    plt.savefig(f'{OUT_DIR}/clustered_user_item_embeddings_3d_nn_{N_NEIGHBORS}_md_{MIN_DIST}_{time.strftime("%Y%m%d_%H%M%S")}.png')
    logger.info(f"3D embedding plots saved to {OUT_DIR}.")