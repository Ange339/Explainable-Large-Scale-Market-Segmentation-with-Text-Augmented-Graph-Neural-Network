import os
import sys
import logging
import pathlib
import argparse
import yaml
import pprint
import time
from collections import Counter, defaultdict
from tqdm import trange
import random

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch import optim

import matplotlib.pyplot as plt

from torch_geometric.data import Data
import torch_geometric.transforms as T
from torch_geometric.loader import NeighborLoader, LinkNeighborLoader
from torch_geometric.nn import Node2Vec
from baseline_models import Node2VecEmbedding
from src.data_loader import GraphLoader
from src.batch_loader import BatchLoader
from src.sampling import NegativeSampler
from src.loss import LossFunction
from src.registry import MODEL_REGISTRY
from src.utils import *

from torch_geometric.utils import to_networkx
from node2vec import Node2Vec
import networkx as nx


sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Logging
DIR = pathlib.Path(__file__).parent.resolve()
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

log_level_name = os.getenv("LOG_LEVEL", "DEBUG").upper()
log_level = getattr(logging, log_level_name, logging.DEBUG)
logging.basicConfig(level=log_level)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s"
)
file_handler = logging.FileHandler(f"./trainLog/training_node2vec_{time.strftime('%Y%m%d_%H%M%S')}.log")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)


# Parser
parser = argparse.ArgumentParser(description="Load configuration file")
parser.add_argument("--config", type=str, default=f"{DIR}/config.yaml", help="Path to YAML config file")
args, unknown = parser.parse_known_args()

with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)

logger.info("Configuration:")
logger.info(pprint.pformat(cfg))

################################################################################################
############################               DATA LOAD             ###############################
################################################################################################
OUT_DIR = DIR / cfg.get("out_dir", "out_dir")
os.makedirs(OUT_DIR, exist_ok=True)

# Prepare the data
graph_loader = GraphLoader(cfg)
graph_data, data = graph_loader.load()

# REDEFINE THE DATA
interactions = data["interactions"]
num_users = interactions.select("user_id_hashed").unique().height
num_items = interactions.select("book_id_hashed").unique().height
user_map = (
    interactions
    .select("user_id_hashed")
    .unique()
    .with_row_index("user_id_new", offset=0)
)

item_map = (
    interactions
    .select("book_id_hashed")
    .unique()
    .with_row_index("item_id_new", offset=user_map.height)
)

# shift item ids so users/items occupy disjoint node-id ranges
interactions = (
    interactions
    .join(user_map, on="user_id_hashed")
    .join(item_map, on="book_id_hashed")
    .select(["user_id_new", "item_id_new"])
)

edge_index = torch.tensor(
    interactions
        .select([
            pl.col("user_id_new").cast(pl.Int64),
            pl.col("item_id_new").cast(pl.Int64),
        ])
        .to_numpy()
        .T,
    dtype=torch.long,
)


graph_data = Data(
    edge_index=edge_index,
    num_nodes=num_users + num_items
)  # overwrite graph_data for a unipartite version

train_data, val_data, test_data = T.RandomLinkSplit( 
    num_val=cfg.get("val_size", 0.1), 
    num_test=cfg.get("test_size", 0.1), 
    disjoint_train_ratio=cfg.get("disjoint_train_ratio", 0.0), 
    neg_sampling_ratio=0, 
    add_negative_train_samples=False, # custom sampler for training 
)(graph_data)

logger.info(f"Train data: {train_data}")
logger.info(f"Validation data: {val_data}")

train_edges = train_data.edge_label_index.t().tolist()
logger.info(f"Number of training edges: {len(train_edges)}")
val_edges = val_data.edge_label_index.t().tolist()
logger.info(f"Number of validation edges: {len(val_edges)}")
test_edges = test_data.edge_label_index.t().tolist()
logger.info(f"Number of test edges: {len(test_edges)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# val_data = val_data.to(device)
# test_data = test_data.to(device)


G = to_networkx(graph_data, 
                to_undirected=True)


edges = list(G.edges())
random.shuffle(edges)

n_total = len(edges)
n_train = int(0.8 * n_total)
n_val = int(0.1 * n_total)

# train_edges = edges[:n_train]
# val_edges   = edges[n_train:n_train + n_val]
# test_edges  = edges[n_train + n_val:]


G_train = nx.Graph()
G_train.add_nodes_from(G.nodes())
G_train.add_edges_from(train_edges)

################################################################################################
############################                MODEL                ###############################
################################################################################################

n2v = Node2Vec(
    G_train,
    dimensions=cfg.get('node2vec_dim', 64),
    walk_length=cfg.get('walk_length', 30),
    num_walks=cfg.get('num_walks', 10),
    p=cfg.get('node2vec_p', 1.0),              # return parameter
    q=cfg.get('node2vec_q', 1.0),              # in-out parameter
    workers=4,
    seed=42,
)

model = n2v.fit(
    window=10,
    min_count=1,
    batch_words=4,
)

################################

def score_edges(emb: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index  # each shape [num_edges]
    logits = (emb[src] * emb[dst]).sum(dim=-1)
    return torch.sigmoid(logits)

def evaluate(embeddings, pos_edges, neg_edges):
    pos_edges_tensor = torch.tensor(pos_edges, dtype=torch.long).t().to(device)
    neg_edges_tensor = torch.tensor(neg_edges, dtype=torch.long).t().to(device)

    logger.debug(f"Positive edges: {pos_edges_tensor.size()}")

    pos_scores = score_edges(embeddings, pos_edges_tensor)
    neg_scores = score_edges(embeddings, neg_edges_tensor)

    preds = torch.cat([pos_scores, neg_scores], dim=0)
    edge_label = torch.cat([torch.ones(pos_scores.size(0), device=device), torch.zeros(neg_scores.size(0), device=device)], dim=0)

    auc = compute_auc(preds, edge_label)
    avg_precision = compute_average_precision(preds, edge_label)

    precision_at_ks = {}
    recall_at_ks = {}
    k = cfg.get('retrieval_k', [10,100,1000,10000,100000])
    for ki in k:
        precision_at_ks[f'precision_at_{ki}'] = compute_precision_at_k(preds, edge_label, k=ki)
        recall_at_ks[f'recall_at_{ki}'] = compute_recall_at_k(preds, edge_label, k=ki)

    result = {
        "auc": auc,
        "average_precision": avg_precision
    }

    result.update(precision_at_ks)
    result.update(recall_at_ks)
    return result


embeddings = [model.wv[str(node)] for node in G_train.nodes()]
embeddings = torch.tensor(embeddings, dtype=torch.float).to(device)

logger.info(f"Embeddings: {embeddings.size()}")

if cfg.get("test_reporting", False):
    pos_edges = val_edges
else:
    pos_edges = test_edges

neg_edges = [(random.randint(0, num_users - 1), random.randint(num_users, num_users + num_items -1)) for _ in range(len(pos_edges)*10)]

result = evaluate(embeddings, pos_edges, neg_edges)

logger.info(f"Evaluation Results: {result}")

tempFilePath = OUT_DIR / f"node2vec_{time.strftime('%Y%m%d_%H%M%S')}.txt"
with open(tempFilePath, "w") as f:
    for metric in result:
        f.write(f"{metric}: {result[metric]}\n")
logger.info(f"Best model metrics saved to {tempFilePath}")
