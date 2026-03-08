import os
import sys
import logging
import pathlib
import argparse
import yaml
import pprint
import time
import itertools
import subprocess
import copy

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

from bert_topic import BERTopicClustering
from loader import DataLoader, PrepareDocuments
from evaluation import ClusteringEvaluation
from gensim.corpora import Dictionary 
from sklearn.decomposition import PCA

nr_topic_list = [2,5,10,15,20,25,30,35,40]

## Load configuration
IS_TUNE = False
CONFIG_PATH = './Exp2_Clustering/full_config.yaml'
bertopic_path = "/home/3121346/thesis/graph_neural_network/Exp2_Clustering/Model_1_book_bertopic_model_20260218_184524"
embedding_path = "/home/3121346/thesis/graph_neural_network/FullTrain/SampleResults/full_embedding3.pt"

parser = argparse.ArgumentParser(description="Load configuration file")
parser.add_argument("--config", type=str, default=CONFIG_PATH, help="Path to YAML config file")
args, unknown = parser.parse_known_args()

with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)


OUT_DIR = cfg['out_dir']

# Logging
DIR = pathlib.Path(__file__).parent.resolve()
os.makedirs(OUT_DIR, exist_ok=True)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging_level = logging.INFO
logging.basicConfig(level=logging_level, format="%(asctime)s - %(message)s")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
file_handler = logging.FileHandler(f"./Exp2_Clustering/Logs/MERGE_BERTOPIC_{time.strftime('%Y%m%d_%H%M%S')}.log")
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

## Prepare documents

Loader = DataLoader(
    embedding_model=embedding_path,
    review_path=ReviewPath,
    description_path=DescriptionPath,
    edge_list_path = EdgeListPath,
    id_map = IdMapPath
)
reviews = Loader.load_review()
descriptions = Loader.load_description()
id_map = Loader.load_id_map()
edge_list = Loader.load_edge_list()
_, embeddings = Loader.load_embedding()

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

document_tokenized = [doc.split() for doc in book_documents]
# user_documents_dict = Dictionary(user_documents_tokenized)
dictionary = Dictionary(document_tokenized)


del reviews
del descriptions
del merged_reviews
del merged_descriptions
del user_documents_df
del book_documents_df
del edge_list
del id_map


type = "book"
Valuation = ClusteringEvaluation()
if IS_TUNE:
    results = []
    for nr_topic in nr_topic_list:
        logger.info(f"Processing BERTopic model with {nr_topic} topics...")
        bertopic_model = BERTopic.load(bertopic_path)
        bertopic_model.reduce_topics(book_documents, nr_topics=nr_topic)

        topics = bertopic_model.topics_
        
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

        valResults = {
            f'{type}_num_topics': len(bertopic_model.get_topic_info()),
            f'{type}_clustering_metrics': clustering_metrics,
            f'{type}_coherence': coherence,
            f'{type}_puw': puw,
            f'{type}_additional_metric': additional_metric,
            f'{type}_topic_list': topic_list
        }
        results.append(valResults.copy())

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUT_DIR}/FULL_BERTOPIC_RESULTS_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
    logger.info("Saved all tuning results.")

else:
    bertopic_model = BERTopic.load(bertopic_path)
    bertopic_model.reduce_topics(book_documents, nr_topics=cfg['nr_topics'])
    topics = bertopic_model.topics_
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


    if cfg.get('save_results', False):
        topic_df = pd.DataFrame({
            'id': [i for i in range(len(topics))],
            'topic': topics
        })
        topic_df.to_csv(f"{OUT_DIR}/FULL_{type}_topic_assignments_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)

        topic_info = topic_info.drop(columns=["Representative_Docs"])
        topic_info.to_csv(f"{OUT_DIR}/FULL_{type}_topic_info_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
    
    logger.info("Finished processing BERTopic model.")