import numpy as np
import polars as pl
import torch
import torch_geometric.transforms as T
import torch.nn.functional as F
from torchmetrics.classification import AveragePrecision, AUROC
from torch_geometric.utils import negative_sampling

from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
import seaborn as sns

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

## Split
def random_link_split(cfg):
    """
    Split the graph data into train/val/test sets.
    """

    train_val_test_split = T.RandomLinkSplit(
        num_val=cfg.get("val_size", 0.1),
        num_test=cfg.get("test_size", 0.1),
        disjoint_train_ratio=cfg.get("disjoint_train_ratio", 0.0),
        neg_sampling_ratio=0, # This is only for the validation/testing purpose --> disable it 
        add_negative_train_samples=False, # We will add negative samples with a custom sampler for the training data
        edge_types=("user", "interacts", "item"),
        rev_edge_types=("item", "rev_interacts", "user"),
    )

    seed = cfg.get("seed", None)
    if seed is None:
        return train_val_test_split

    def split_fn(data):
        # Save+restore RNG state automatically (CPU + CUDA)
        with torch.random.fork_rng(
            devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else None
        ):
            torch.manual_seed(seed)
            return train_val_test_split(data)

    return split_fn


def validate_edge_indices(data):
    """
    Validate the edge indices in the graph data.
    """
    all_index = set()
    edge_index = data["user", "interacts", "item"].edge_index
    for u, v in zip(edge_index[0], edge_index[1]):
        all_index.add((u.item(), v.item()))
    
    all_label_index = set()
    edge_label_index = data["user", "interacts", "item"].edge_label_index
    for u, v in zip(edge_label_index[0], edge_label_index[1]):
        all_label_index.add((u.item(), v.item()))

    assert len(all_index) == len(edge_index[0])
    assert len(all_label_index) == len(edge_label_index[0])

    intersection = all_index.intersection(all_label_index)
    

    if len(intersection) > 0:
        logger.warning(f"Warning: Overlapping edges found between edge_index and edge_label_index")
        logger.info(f"Overlapping edges size: {len(intersection)}")




## Metrics
def compute_auc(y_scores, y_true):
    "AUC is obtained by trapezoidal interpolation of the precision"
    y_true = y_true.long()
    y_scores = torch.sigmoid(y_scores)  # Apply sigmoid to logits
    score = AUROC(task="binary")(y_scores, y_true).item()
    return score

def compute_average_precision(y_scores, y_true):
    "Area under the precision-recall curve"
    y_true = y_true.long()
    y_scores = torch.sigmoid(y_scores)  # Apply sigmoid to logits
    score = AveragePrecision(task="binary")(y_scores, y_true).item()
    return score


def compute_recall_at_k(y_scores, y_true, k=10):
    """
    Compute recall@k for binary link prediction.
    It measures the proportion of correctly identified relevant items in the top K recommendations out of the total number of relevant items in the dataset
    y_scores: Tensor of predicted scores (logits or probabilities).
    y_true: Tensor of true binary labels (0 or 1).
    k: Number of top elements to consider.
    """
    # Ensure y_scores and y_true are 1D tensors
    if y_scores.dim() > 1:
        y_scores = y_scores.view(-1)
    if y_true.dim() > 1:
        y_true = y_true.view(-1)

    # Ensure k does not exceed the number of elements
    k = min(k, y_scores.size(0))
    # Get indices of top-k predictions
    _, topk_indices = torch.topk(y_scores, k)
    # Select the true labels at these indices
    topk_true = y_true[topk_indices]
    # Number of relevant items in top-k
    relevant_in_topk = topk_true.sum().item()
    # Total number of relevant items
    total_relevant = y_true.sum().item()
    if total_relevant == 0:
        return 0.0
    # Recall@k = relevant_in_topk / total_relevant
    recall_at_k = relevant_in_topk / total_relevant
    return recall_at_k

def compute_precision_at_k(y_scores, y_true, k=10):
    """
    Compute precision@k.
    It measures the proportion of correctly identified relevant items in the top K recommendations out of the total number of recommended items.
    y_scores: Tensor of predicted scores (logits or probabilities).
    y_true: Tensor of true binary labels (0 or 1).
    k: Number of top elements to consider.
    """
    
    if y_scores.dim() > 1:
        y_scores = y_scores.view(-1)
    if y_true.dim() > 1:
        y_true = y_true.view(-1)

    # Get indices of top-k predictions
    _, topk_indices = torch.topk(y_scores, k)

    # Select the true labels at these indices
    topk_true = y_true[topk_indices]
    
    # Number of relevant items in top-k
    relevant_in_topk = topk_true.sum().item()
    
    # Precision@k = relevant_in_topk / k
    precision_at_k = relevant_in_topk / k
    return precision_at_k

## Evaluation
@torch.no_grad()
def evaluate(data, model, loss_functions, kl_beta, cfg):
    model.eval()
    z_dict, mu_dict, logvar_dict = model(data)

    # Edge extraction
    edge_label = data["user", "interacts", "item"].edge_label
    edge_label_index = data["user", "interacts", "item"].edge_label_index
    pos_mask = edge_label == 1
    positive_index = edge_label_index[:,pos_mask]
    negative_index = edge_label_index[:,~pos_mask]

    # Decode
    pos_preds = model.decode(z_dict['user'], z_dict['item'], positive_index)
    neg_preds = model.decode(z_dict['user'], z_dict['item'], negative_index)
    preds = torch.cat([pos_preds, neg_preds])

    # Scores
    loss_recon = loss_functions.reconstruction_loss(preds, edge_label).item()

    if cfg.get("variational", False):
        mu, logvar = torch.cat([mu_dict['user'], mu_dict['item']]), torch.cat([logvar_dict['user'], logvar_dict['item']])
        loss_kl = loss_functions.kl_loss(mu, logvar, beta=kl_beta).item()
    else:
        loss_kl = 0

    loss = loss_recon + loss_kl

    auc = compute_auc(preds, edge_label)
    avg_precision = compute_average_precision(preds, edge_label)

    precision_at_ks = {}
    recall_at_ks = {}
    k = cfg.get('retrieval_k', [10,100,1000,10000,100000])
    for ki in k:
        precision_at_ks[f'precision_at_{ki}'] = compute_precision_at_k(preds, edge_label, k=ki)
        recall_at_ks[f'recall_at_{ki}'] = compute_recall_at_k(preds, edge_label, k=ki)

    result = { 
        "loss": loss,
        "loss_recon": loss_recon,
        "loss_kl": loss_kl,
        "auc": auc,
        "average_precision": avg_precision
    }

    result.update(precision_at_ks)
    result.update(recall_at_ks)

    return result


## Visualization
## Obtain embeddings from trained model
@torch.no_grad()
def get_embeddings(model):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    user_embeddings = model.user_embedding.weight.detach().cpu().numpy()
    item_embeddings = model.item_embedding.weight.detach().cpu().numpy()
    return user_embeddings, item_embeddings

def tsne_transform(embeddings, title, filename):
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embeddings_2d[:, 0], y=embeddings_2d[:, 1], alpha=0.7)
    plt.title(title)
    plt.savefig(filename)
    plt.close()

    return embeddings_2d