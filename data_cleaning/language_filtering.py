"""
Corect some errors and add new filter
This files are supposed to store only the textual information that can be then analyzed and encoded, nothing else (no graph information)
"""


import gzip
import json
import re
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

import matplotlib.pyplot as plt
import seaborn as sns

from pprint import pprint

import time


DIR = "data/data_text"
n_rows = None

# Load interactions data
interactions = pl.read_parquet(os.path.join(DIR, "interactions_filtered.parquet"), n_rows=n_rows)

### FILTERING CONDITION ###

is_english = pl.col('language') == 'eng'
is_confident = pl.col('language_confidence') >= 0.8
is_not_short = pl.col('n_tokens') >= 5
is_not_long = pl.col('n_tokens') <= 4000  # Only for reviews

# Main
start = time.time()

#Reviews

reviews = pl.read_parquet(os.path.join(DIR, "data_text/reviews.parquet"), n_rows=n_rows)
reviews = reviews[:, :10] # Select only the relevant information

print(f"Reviews before date filtering: {reviews.shape[0]}")
reviews = reviews.join(interactions.select(['user_id', 'book_id']), on = ['user_id', 'book_id'], how = 'inner') # keep only reviews in interactions
print(f"Reviews after date filtering: {reviews.shape[0]}")

reviews = reviews.with_columns(
    pl.when(is_english & is_confident & is_not_short & is_not_long)
      .then(1)
      .otherwise(0)
      .alias('filtered')
)


print(f"Filtered reviews: {reviews['filtered'].sum()} over {reviews.shape[0]}")


print(f"Done in {time.time() - start:.2f} seconds")

### Description

descriptions = pl.read_parquet(os.path.join(DIR, "data_text/descriptions.parquet"), n_rows=n_rows)
descriptions = descriptions[:, :9]

print(f"Descriptions before date filtering: {descriptions.shape[0]}")
descriptions = descriptions.join(interactions.select('book_id').unique(), on = 'book_id', how = 'inner') # keep only books in interactions
print(f"Descriptions after date filtering: {descriptions.shape[0]}")

descriptions = descriptions.with_columns(
    pl.when(is_english & is_confident & is_not_short)
      .then(1)
      .otherwise(0)
      .alias('filtered')
)
print(f"Filtered descriptions: {descriptions['filtered'].sum()} over {descriptions.shape[0]}")
print(f"Done in {time.time() - start:.2f} seconds")

with pl.Config(tbl_cols=-1):
    print(descriptions)
    print(reviews)


print(f"Saving..")
reviews.write_parquet(os.path.join(DIR, "reviews_filtered.parquet"), compression_level = 10)
descriptions.write_parquet(os.path.join(DIR, "descriptions_filtered.parquet"), compression_level = 10)
print('Done')
