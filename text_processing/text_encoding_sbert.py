import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import polars as pl
import torch

import matplotlib.pyplot as plt
import seaborn as sns


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


print(f"Using torch version {torch.__version__} with {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
print("CUDA available:", torch.cuda.is_available())
print("Number of GPUs:", torch.cuda.device_count())


n_rows = None

DIR = 'data/data_text'
WORK_DIR = 'text_processing'
start_time = time.time()
process_description = True
process_reviews = False

## SBERT parameters
SBERT_model = "all-MiniLM-L6-v2"
batch_size=64
device = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else 'cpu'


# Important, you need to shield your code with if __name__. 
# Otherwise, CUDA runs into issues when spawning new processes.
if __name__ == "__main__":
    # SBERT import
    print(f"Importing SBERT {SBERT_model}")
    model = SentenceTransformer(SBERT_model)
    print(f"Model imported in {(time.time()-start_time)/60:.2f} minutes")

    ## Compute embeddings

    def sbert_encode(texts):
        # Start the multi-process pool on all available CUDA devices
        # pool = model.start_multi_process_pool()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            device=device,
            show_progress_bar=True
        )
        
        return embeddings

    if process_description:
        descriptions = pl.read_parquet(os.path.join(DIR, "descriptions_filtered.parquet"), n_rows = n_rows, columns = ['book_id', 'book_name', 'description'])
        descriptions = descriptions.fill_null("")
        descriptions = descriptions.with_columns(
            (pl.col("book_name") + ".\n " + pl.col("description")).alias("text")
        )

        descriptions_text = descriptions['text'].to_list()
        print(descriptions_text[:2])
        descriptions_embeddings = sbert_encode(descriptions_text)
        print(f"Descriptions embedding with shape {descriptions_embeddings.shape} done in {(time.time()-start_time)/60:.2f} minutes")

        df_descriptions_embeddings = pl.from_numpy(descriptions_embeddings, orient='row')
        df_descriptions_embeddings = pl.concat([descriptions.select(['book_id']), df_descriptions_embeddings], how='horizontal')
        df_descriptions_embeddings.write_parquet(os.path.join(DIR, 'embeddings_descriptions_sbert_pt.parquet'), compression="zstd", compression_level = 10)
        print(f"Memory usage: {df_descriptions_embeddings.estimated_size('gb'):.2f} GB")
        print(f"Descriptions embeddings saved in {(time.time()-start_time)/60:.2f} minutes")
        print(df_descriptions_embeddings)

    if process_reviews:
        reviews = pl.read_parquet(os.path.join(DIR, "reviews_filtered.parquet"), n_rows = n_rows, columns = ['book_id', 'user_id', 'book_review'])
        reviews_text = reviews['book_review'].to_list()
        reviews_embeddings = sbert_encode(reviews_text)
        print(f"Reviews embedding with shape {reviews_embeddings.shape} done in {(time.time()-start_time)/60:.2f} minutes")
        df_reviews_embeddings = pl.from_numpy(reviews_embeddings, orient='row')
        df_reviews_embeddings = pl.concat([reviews.select(['book_id', 'user_id']), df_reviews_embeddings], how='horizontal')
        df_reviews_embeddings.write_parquet(os.path.join(DIR, 'embeddings_reviews_sbert_pt.parquet'), compression="zstd", compression_level = 10)
        print(f"Memory usage: {df_reviews_embeddings.estimated_size('gb'):.2f} GB")
        print(f"Reviews embeddings saved in {(time.time()-start_time)/60:.2f} minutes")
        print(df_reviews_embeddings)

    print(f"Done")