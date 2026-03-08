"""
Filter Interactions by dates
"""

import os
import pandas as pd
import polars as pl
import time


DIR = 'data'
filename = os.path.join(DIR, "interactions.parquet")
interactions = pl.read_parquet(filename, n_rows = None)


## Years
interactions = interactions.with_columns(
    pl.col("date_added").cast(pl.Date)
)

interactions = interactions.with_columns(
    pl.col('date_added').dt.year().alias('date_year')
)

interactions_summary = interactions.group_by('date_year').agg(
    pl.col('user_id').n_unique().alias('n_user_unique'),
    pl.col('book_id').n_unique().alias('n_book_unique'),
    pl.len().alias('count')
).sort('date_year')

with pl.Config(tbl_rows=-1):
    print("Summary by years")
    print(interactions_summary)

### I will select only those from 2015 - 2017
interactions = interactions.filter(pl.col('date_year') >= 2015).drop('date_year')

with pl.Config(tbl_cols=-1):
    print("Summary")
    print(interactions)
    print(f"Number of unique users: {interactions['user_id'].n_unique():_}")
    print(f"Number of unique books: {interactions['book_id'].n_unique():_}")
    print(f"Number of edges: {len(interactions):_}")

interactions.write_parquet(DIR + '/interactions_filtered.parquet', compression_level = 10)