"""
Create two files containing users and books information
"""

import os
import pandas as pd
import polars as pl
import time

import gzip
import json
import re
import os
import sys


head = None
DIR = "data"
gr_DIR = 'gr_data_original'
start_time = time.time()


## Load interactions
filename = os.path.join(DIR, "interactions_filtered.parquet")
interactions = pl.read_parquet(filename, n_rows = head)

## Load Descriptions
filename = os.path.join(DIR, "data_text/descriptions.parquet")
descriptions = pl.read_parquet(filename, n_rows = head, columns = ['book_id', 'book_name', 'publication_date', 'description'])


## Load genres
filename = os.path.join(DIR, "gr_book_genres.parquet")
books = pl.read_parquet(filename, n_rows = head) # De facto this is also a book dataset
books = books.join(interactions.select('book_id').unique(), on = 'book_id', how = 'inner') # keep only books in interactions

### Books
genres_columns = books.columns[1:]
books = books.with_columns(pl.max_horizontal(genres_columns).alias('max_genre'))

books = books.with_columns(genre = 
   pl.coalesce(
      pl.when(pl.col(name) == pl.col('max_genre'))
        .then(pl.lit(name))
      for name in genres_columns
   )
)
books = books.with_columns(
    pl.when(pl.col('max_genre') == 0)
    .then(pl.lit('Unknown'))
    .otherwise(pl.col('genre'))
    .alias('genre')
).fill_null('Unknown')

books = books.drop(['max_genre'] + genres_columns)

print(f"{books.filter(pl.col('genre') == 'Unknown').shape[0]} books have no genre")


## Complete the book dataset
print(f"Data shape before joining with descriptions: {books.shape}")
books = books.join(descriptions, on = 'book_id')
print(f"Data shape after joining with descriptions: {books.shape}")


## Users
users = interactions.select(['book_id', 'user_id'])
users = users.join(books.select('book_id', 'genre'), on = 'book_id', how = 'left')

#### For now, we're going to filter out the unknown books genre so it doesn't affect the count
users = users.filter(pl.col('genre') != 'Unknown')
users = users.with_columns(
    pl.col('user_id').count().over(['user_id', 'genre']).alias('genre_count')
)
users = users.with_columns(
    pl.col('genre_count').max().over(['user_id']).alias('genre_max')
)
users = users.filter(
    pl.col('genre_count') == pl.col('genre_max') # keep only the most frequent genre for each user
)

users = users.select(['user_id', 'genre'])
print(f"{users.filter(pl.col('user_id').is_duplicated()).n_unique('user_id')} of users are in multiple genres")
users = users.unique('user_id')

### Join back, fill the null value as Unknowns
users = interactions.select(['user_id']).unique().join(users, on = 'user_id', how='left')
print(f"{users['genre'].is_null().sum()} users have no genre")

users = users.with_columns(pl.col('genre').fill_null('Unknown'))


## Hashing
users = users.with_columns(
    (pl.col('user_id').rank(method='dense', descending=True)-1).alias('user_id_hashed'),
)

max_user = users['user_id_hashed'].max()

books = books.with_columns(
    (pl.col('book_id').rank(method='dense', descending=True) + max_user).alias('book_id_hashed'),
)

print(f"Interactions shape before: {interactions.shape}")
interactions = interactions.join(users.select(['user_id', 'user_id_hashed']), on='user_id')
interactions = interactions.join(books.select(['book_id', 'book_id_hashed']), on='book_id')
print(f"Shape after: {interactions.shape}")

with pl.Config(tbl_cols=-1):
    print(users)
    print(books)


# Save
interactions.write_parquet(os.path.join(DIR, "interactions_hashed.parquet"), compression_level = 10)
users.write_parquet(os.path.join(DIR, "users.parquet"), compression_level = 10)
books.write_parquet(os.path.join(DIR, "books.parquet"), compression_level = 10)

print(f"Done")