
import os
import sys
import logging
import pathlib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import yaml
import pprint
import time
import itertools
import subprocess
import copy
from collections import Counter, defaultdict
from tqdm import trange

import numpy as np
import pandas as pd
import polars as pl

from umap import UMAP
from sklearn.cluster import KMeans
from hdbscan import HDBSCAN

import matplotlib.pyplot as plt

from bert_topic import BERTopicClustering
from loader import DataLoader, PrepareDocuments
from evaluation import ClusteringEvaluation
from gensim.corpora import Dictionary 


# Configuration

ISDEBUG = False
REDUCE_OUTLIERS = False
TUNING = False
DOFULL = False
SKIPMODELS = [2,3,4,6] # Skip models 

CONFIG_PATH = ""
if DOFULL:
    CONFIG_PATH = './Exp2_Clustering/full_config.yaml'
else:
    CONFIG_PATH = './Exp2_Clustering/config.yaml'

SEARCH_SPACE = {
    "min_cluster_size": [20,30,40,50],
    "min_samples": [None, 10, 20],
    "cluster_selection_epsilon": [0,0, 0.1, 0.2, 0.5],
    "cluster_selection_method": ["eom", "leaf"]
}

# SEARCH_SPACE = {
#     "n_clusters": [2,5,10,20],
#     # "n_clusters": [200, 250, 300, 350, 400, 450, 500],
# }

## Load configuration
parser = argparse.ArgumentParser(description="Load configuration file")
parser.add_argument("--config", type=str, default=CONFIG_PATH, help="Path to YAML config file")
args, unknown = parser.parse_known_args()

with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)
OUT_DIR = cfg['out_dir']
LOG_DIR = cfg.get('log_dir', OUT_DIR)  # Use out_dir if log_dir is not specified

# Logging
DIR = pathlib.Path(__file__).parent.resolve()
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging_level = logging.INFO
logging.basicConfig(level=logging_level, format="%(asctime)s - %(message)s")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
file_handler = logging.FileHandler(f"{LOG_DIR}/experiment2_BerTopic_{time.strftime('%Y%m%d_%H%M%S')}.log")
formatter = logging.Formatter(
    "%(asctime)s - %(message)s"
)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logging.getLogger("gensim").setLevel(logging.WARNING) # Suppress gensim info logs


logger.info("Configuration:")
logger.info(pprint.pformat(cfg))

EmbeddingModelPath = cfg['embeddings_path'] # Path to the original embedding
ReviewPath = f"../data/reviews_lemmas2.parquet" # Path to the review data    LEMMA   
DescriptionPath = f"../data/descriptions_lemmas2.parquet" # Path to the description data     LEMMA 
IdMapPath = f"{cfg['data_path']}/{cfg['id_map_path']}" # Path to the id map
EdgeListPath = f"{cfg['data_path']}/{cfg['edge_list_path']}" # Path to the edge list


def grid_params(SEARCH_SPACE):
    keys = list(SEARCH_SPACE.keys())
    values = list(SEARCH_SPACE.values())
    all_params = []
    for combination in itertools.product(*values):
        if len(combination) > 2 and combination[0] is not None and combination[1] is not None and combination[1] > combination[0]: # If min_samples is greater than min_cluster_size, skip this combination
            continue
        params = dict(zip(keys, combination))
        all_params.append(params)
    return all_params

######### Train

Loader = DataLoader(
    embedding_model=None,
    review_path=ReviewPath,
    description_path=DescriptionPath,
    edge_list_path = EdgeListPath,
    id_map = IdMapPath
)
reviews = Loader.load_review()
descriptions = Loader.load_description()
id_map = Loader.load_id_map()
edge_list = Loader.load_edge_list()

logger.info(f"Loaded reviews: {reviews.shape}, descriptions: {descriptions.shape}, id_map: {id_map.shape}, edge_list: {edge_list.shape}")
logger.info(f"Number of unique users in reviews: {reviews['user_id'].n_unique()}, unique books in reviews: {reviews['book_id'].n_unique()}")
logger.info(f"Number of unique users in edge list: {edge_list['user_id'].n_unique()}, unique books in edge list: {edge_list['book_id'].n_unique()}")

reviews = reviews.drop(['mapped_user_id', 'mapped_book_id'], strict=False)
descriptions = descriptions.drop(['mapped_book_id'], strict=False)

## Prepare documents
Preparer = PrepareDocuments(
    reviews=reviews,
    descriptions=descriptions,
    id_map=id_map,
    edge_list=edge_list
)
merged_reviews, merged_descriptions = Preparer.mergeMap()

logger.info(f"Number of reviews: {merged_reviews.shape[0]} ")
logger.info(f"Number of descriptions: {merged_descriptions.shape[0]} ")

user_documents_df = Preparer.prepareUserDocuments(merged_reviews)
user_documents_df = user_documents_df.sort('mapped_user_id')
user_documents_df = Preparer.furtherCleaning(user_documents_df)
user_id = user_documents_df['mapped_user_id'].to_list()
user_documents = user_documents_df['document'].to_list()

book_documents_df = Preparer.prepareItemDocuments(merged_reviews, merged_descriptions)
book_documents_df = book_documents_df.sort('mapped_book_id')
book_documents_df = Preparer.furtherCleaning(book_documents_df)
book_id = book_documents_df['mapped_book_id'].to_list()
book_documents = book_documents_df['document'].to_list()
logger.info(f"Number of user documents: {len(user_documents)}")
logger.info(f"Number of book documents: {len(book_documents)}")

# book_documents = [doc if len(doc.split()) > 50 else "" for doc in book_documents]

logger.info(f"Empty user documents: {sum([1 for doc in user_documents if not doc.strip()])}")
logger.info(f"Empty book documents: {sum([1 for doc in book_documents if not doc.strip()])}")

user_documents_tokenized = [doc.split() for doc in user_documents]
book_documents_tokenized = [doc.split() for doc in book_documents]
user_documents_dict = Dictionary(user_documents_tokenized)
book_documents_dict = Dictionary(book_documents_tokenized)

del reviews
del descriptions
del merged_reviews
del merged_descriptions
del user_documents_df
del book_documents_df
del edge_list
del id_map

Valuation = ClusteringEvaluation()

## load embeddings paths
EmbeddingModelPaths = []
with open(cfg["embeddings_path"], 'r') as f:
    for line in f:
        EmbeddingModelPaths.append(line.strip())
        if ISDEBUG:
            logger.info(f"Debug mode active, breaking after first embedding path.")
            break
        break

# EmbeddingModelPaths = ["/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/latent_embeddings_20260201_223303.pt"] # Full train
# EmbeddingModelPaths.append("/home/3121346/thesis/graph_neural_network/output_sample/node2vec_embedding_20260130_195951.pt") # node2vec sample

if DOFULL:
    logger.info(f"Running in FULL mode: OVERWRITING EmbeddingModelPaths with full train embedding path.")
    EmbeddingModelPaths = ["/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/latent_embeddings_20260201_223303.pt"] # Full train

def train_bertopic_model(cfg, embeddings, document, document_tokenized, dictionary, type = "user", valResults = None, name = ""):
    bertopic_model = BERTopicClustering(cfg).model()
    if ISDEBUG:
        logger.info("Debug mode active, printing model configurations.")
        logger.info(f"BERTopic model config: {bertopic_model.get_params()}")
    logger.info(f"Training BERTopic model for {type} documents...")
    topics, probs = bertopic_model.fit_transform(document, embeddings=embeddings)
    logger.info(f"Number of topics for {type}: {len(bertopic_model.get_topic_info())}")

    num_outliers = list(topics).count(-1)
    logger.info(f"Number of outliers in {type} topics: {num_outliers} ({num_outliers/len(topics)*100:.2f}%)")

    if cfg['clustering']['name'] == "hdbscan" and REDUCE_OUTLIERS:
        logger.info("Reducing outliers...")
        if -1 not in topics:
            logger.info(f"No outliers detected in {type} topics. Skipping outlier reduction for {type}.")
        elif all([topic == -1 for topic in topics]):
            logger.warning(f"All {type} documents are classified as outliers. Skipping outlier reduction for {type}.")
        else:
            logger.info(f"Outliers detected in {type} topics. Reducing outliers...")
            topics = bertopic_model.reduce_outliers(document, topics, strategy="c-tf-idf")
            bertopic_model.update_topics(
                document, topics = topics, 
                vectorizer_model=bertopic_model.vectorizer_model, 
                ctfidf_model=bertopic_model.ctfidf_model, 
                representation_model=bertopic_model.representation_model
                )
    
    topic_info = bertopic_model.get_topic_info()
    logger.info(f"{type.capitalize()} Topic Info\n: {topic_info[['Topic', 'Count', 'Name']]}")
    topic_list = Preparer.prepareTopicList(bertopic_model)
    logger.info(f"{type.capitalize()} Topic List\n: {topic_list}")
    clustering_metrics = Valuation.compute_silhouette_score(embeddings, topics)
    coherence = Valuation.compute_cv2_score(
        topics = topic_list,
        texts = document_tokenized,
        dictionary = dictionary
    )
    puw = Valuation.proportion_of_unique_words(topic_list)
    logger.info(f"For {type}, Clustering: {clustering_metrics}; Coherence: {coherence}; PUW: {puw}") 

    additional_metric = None
    if cfg['clustering']['name'] == "kmeans":
        additional_metric = float(bertopic_model.hdbscan_model.inertia_)
        logger.info(f"KMeans Inertia, {type}: {additional_metric}")
    elif cfg['clustering']['name'] == "hdbscan":
        additional_metric = float(bertopic_model.hdbscan_model.cluster_persistence_.mean())
        logger.info(f"HDBSCAN Cluster Persistence, {type}: {additional_metric}")

    valResults.update({
        f'{type}_num_topics': len(bertopic_model.get_topic_info()),
        f'{type}_num_outliers': num_outliers,
        f'{type}_clustering_metrics': clustering_metrics,
        f'{type}_coherence': coherence,
        f'{type}_puw': puw,
        f'{type}_additional_metric': additional_metric,
        f'{type}_topic_list': topic_list
    })
    if cfg.get('save_results', False):
        topic_df = pd.DataFrame({
            'id': [i for i in range(len(topics))],
            'topic': topics
        })
        topic_df.to_csv(f"{OUT_DIR}/{name}_{type}_topic_assignments_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)

        topic_info = topic_info.drop(columns=["Representative_Docs"])
        topic_info.to_csv(f"{OUT_DIR}/{name}_{type}_topic_info_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)

    return valResults


for i, EmbeddingModelPath in enumerate(EmbeddingModelPaths):
    if SKIPMODELS and (i+1) in SKIPMODELS:
        logger.info(f"Skipping Model_{i+1} as per SKIPMODELS configuration.")
        continue
    name = "Model_" + str(i+1)
    logger.info(f"Processing Model_{i+1} with embedding model at {EmbeddingModelPath}")
    Loader.embedding_model = EmbeddingModelPath
    user_embeddings, book_embeddings = Loader.load_embedding()
    logger.info(f"Loaded embeddings. User embeddings shape: {user_embeddings.shape}, book embeddings shape: {book_embeddings.shape}")

    if TUNING:
        param_grid = grid_params(SEARCH_SPACE)
        logger.info(f"Total configurations to try: {len(param_grid)}")

        all_results = []
        for i, params in enumerate(param_grid):
            logger.info(f"Training configuration {i+1}/{len(param_grid)}: {params}")
            # Update cfg with current parameters
            if cfg['clustering']['name'] == "hdbscan":
                cfg['clustering']['hdbscan_params'].update(params)
            elif cfg['clustering']['name'] == "kmeans":
                cfg['clustering']['kmeans_params'].update(params)
            results = {}
            # logger.info(f"Training for user documents...")
            # results = train_bertopic_model(cfg, user_embeddings, user_documents, user_documents_tokenized, user_documents_dict, type="user", valResults=results)
            logger.info(f"Training for book documents...")
            results = train_bertopic_model(cfg, book_embeddings, book_documents, book_documents_tokenized, book_documents_dict, type="book", valResults=results, name=name)
            all_results.append(results)
            logger.info(f"Completed configuration {i+1}/{len(param_grid)}")
    else:

        results = {}
        logger.info(f"Training for user documents...")
        # results = train_bertopic_model(cfg, user_embeddings, user_documents, user_documents_tokenized, user_documents_dict, type="user", valResults=results)
        logger.info(f"Training for book documents...")
        results = train_bertopic_model(cfg, book_embeddings, book_documents, book_documents_tokenized, book_documents_dict, type="book", valResults=results, name=name)
        logger.info("")

logger.info("All experiments completed.")