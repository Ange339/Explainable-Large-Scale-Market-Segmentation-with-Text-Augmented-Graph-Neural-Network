import polars as pl
import spacy
from itertools import islice
import multiprocessing
import logging
import time


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(
    f"./data_cleaning/log_{time.strftime('%Y%m%d_%H%M%S')}.log"
)
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(message)s")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

BATCH_SIZE = 1000               
SHARD_SIZE = 20000              
N_PROCESS = max(1, min(8, multiprocessing.cpu_count() - 1))
# N_PROCESS = multiprocessing.cpu_count() - 1
ALLOWED_POS = {"NOUN", "ADJ"}


logger.info(f"Using {N_PROCESS} processes for NLP tasks")
logger.info(f"Loading data ...")
description_path = "./data/data_text/descriptions_filtered.parquet"
review_path = "./data/data_text/reviews_filtered.parquet"
edge_list_path = "./data/edge_list.csv"
id_map_path = "./data/id_map.csv"

df_description = pl.read_parquet(description_path)
df_review = pl.read_parquet(review_path)
edge_list = pl.read_csv(edge_list_path)
id_map = pl.read_csv(id_map_path)

# df_description = df_description.sample(fraction=0.01, seed=42)  # DEBUG
# df_review = df_review.sample(fraction=0.01, seed=42)  # DEBUG

logger.info(f"Descriptions loaded: {len(df_description)} records")
logger.info(f"Reviews loaded: {len(df_review)} records")
logger.info(f"Edge list loaded: {len(edge_list)} records")
logger.info(f"ID map loaded: {len(id_map)} records")

### SELECT A SUBSET OTHERWISE OVERKILLING 
class PrepareDocuments:
    def __init__(self, reviews, descriptions, id_map, edge_list):
        self.reviews = reviews
        self.descriptions = descriptions
        self.id_map = id_map
        self.edge_list = edge_list

        self.user_id = self.id_map.filter(pl.col('type') == 'user').drop('type').rename({'id': 'user_id', 'new_id': 'mapped_user_id'})
        self.book_id = self.id_map.filter(pl.col('type') == 'book').drop('type').rename({'id': 'book_id', 'new_id': 'mapped_book_id'})

        self.user_id = self.user_id.with_columns(pl.col('user_id').cast(pl.String))
        self.book_id = self.book_id.with_columns(pl.col('book_id').cast(pl.String))

        self.reviews = self.reviews.with_columns(pl.col('user_id').cast(pl.String))
        self.reviews = self.reviews.with_columns(pl.col('book_id').cast(pl.String))

        self.descriptions = self.descriptions.with_columns(pl.col('book_id').cast(pl.String))

        self.edge_list = self.edge_list.select(['user_id', 'book_id'])
        self.edge_list = self.edge_list.with_columns(pl.col('user_id').cast(pl.String))
        self.edge_list = self.edge_list.with_columns(pl.col('book_id').cast(pl.String))
    
    def mergeMap(self):
        # Merge reviews and descriptions with id_map to get unified document representation
        self.reviews = self.reviews.filter(pl.col("filtered") == 1)
        self.descriptions = self.descriptions.filter(pl.col("filtered") == 1)

        merged_reviews = self.reviews.join(self.edge_list, on=['user_id', 'book_id'], how='inner') # Ensure only reviews present in edge_list are considered
        merged_descriptions = self.descriptions.join(self.book_id, on='book_id', how='inner')
        return merged_reviews, merged_descriptions


preparer = PrepareDocuments(df_review, df_description, id_map, edge_list)
df_review, df_description = preparer.mergeMap()

logger.info(f"After merging with edge list and id map:")
logger.info(f"Descriptions: {len(df_description)} records")
logger.info(f"Reviews: {len(df_review)} records")

### NLP Processing
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])  # keep lemmatizer + POS
def extract_lemmas(texts, nlp):
    i = 0
    for doc in nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=N_PROCESS):
        parts = [t.lemma_.lower() for t in doc if t.is_alpha]
        i += 1
        if i % BATCH_SIZE == 0:
            logger.info(f"Processed {i} documents for lemma extraction")
        yield " ".join(parts)

logger.info(f"Extracting lemmas from descriptions ...")
description_texts = df_description['description_cleaned'].to_list()
description_texts = list(extract_lemmas(description_texts, nlp))
df_description = df_description.with_columns(
    pl.Series(description_texts).alias('description_lemmas')
)
logger.info(f"Done extracting lemmas from descriptions")
df_description.write_parquet("./data/descriptions_lemmas2.parquet")
logger.info(f"Saved lemmas to parquet files")

logger.info(f"Extracting lemmas from reviews ...")
review_texts = df_review['book_review_cleaned'].to_list()
review_texts = list(extract_lemmas(review_texts, nlp))
df_review = df_review.with_columns(
    pl.Series(review_texts).alias('review_lemmas')
)
logger.info(f"Done extracting lemmas from reviews")

df_review.write_parquet("./data/reviews_lemmas2.parquet")
logger.info(f"Saved lemmas to parquet files")