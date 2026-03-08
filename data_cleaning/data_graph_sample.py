" This is used to sample a fraction of data for offline production "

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

import igraph as ig


# g = ig.Graph.Read_GraphML("data/graph.graphml")

# subg = g.vs.select(review_coreness_ge = 3)
# subg = g.induced_subgraph(subg)
# print(f"Subgraph with 3 coreness is is bipartite: {subg.is_bipartite()}, has {subg.vcount()} vertices and {subg.ecount()} edges")


head = None
DIR = "data"
OUTDIR = "data_sample"

os.makedirs(OUTDIR, exist_ok=True)

fraction = 0.1
seed = 42
start_time = time.time()


## Load graph datasets
users = pl.read_parquet(os.path.join(DIR, "users.parquet"), n_rows = head)
books = pl.read_parquet(os.path.join(DIR, "books.parquet"), n_rows = head)
interactions = pl.read_parquet(os.path.join(DIR, "interactions_filtered.parquet"), n_rows = head)
interactions = interactions.with_columns(
    pl.when(pl.col('rating') == 0).then(np.NaN).otherwise(pl.col('rating')).alias('rating') #Just to be sure
)


#### SAMPLE AND NEW HASHING
users = users.sample(fraction = fraction, seed = seed)
books = books.sample(fraction = fraction*2, seed = seed)
users = users.with_columns(
    (pl.col('user_id').rank(method='dense', descending=True)-1).alias('user_id_hashed'),
)
max_user = users['user_id_hashed'].max()
books = books.with_columns(
    (pl.col('book_id').rank(method='dense', descending=True) + max_user).alias('book_id_hashed'),
)

interactions = interactions.join(users.select(['user_id', 'user_id_hashed']), on='user_id')
interactions = interactions.join(books.select(['book_id', 'book_id_hashed']), on='book_id')

## Encode genres
genres = pl.read_csv(os.path.join(DIR, "genres.csv"))
genre_dict = dict(zip(genres['genre'], genres['genre_id']))
users = users.with_columns(
    genre = pl.col('genre').replace(genre_dict).cast(pl.Int64)
)
books = books.with_columns(
    genre = pl.col('genre').replace(genre_dict).cast(pl.Int64)
)


print(f"Graph data loaded in {(time.time() - start_time)/60:.2f} minutes.")

## Load Language files 
descriptions = pl.read_parquet(os.path.join(DIR, "data_text/descriptions_filtered.parquet"), columns = ['book_id', 'filtered'])
reviews = pl.read_parquet(os.path.join(DIR, "data_text/reviews_filtered.parquet"), columns = ['book_id', 'user_id', 'filtered'])

print(f"Description filtered: {descriptions['filtered'].sum()}")
print(f"Reviews filtered: {reviews['filtered'].sum()}")


print(f"Language files loaded in {(time.time() - start_time)/60:.2f} minutes.")

## Filter the edges by langauge 
descriptions = descriptions.filter(pl.col('filtered') == 1).drop('filtered')
reviews = reviews.filter(pl.col('filtered') == 1).drop('filtered')

initial_size = interactions.shape[0]
interactions_with_text = interactions.join(descriptions, on='book_id') ## Joining
interactions_with_text = interactions_with_text.join(reviews, on=['book_id', 'user_id']) ## Consider all the interactions 

users_n = interactions_with_text['book_id'].n_unique()
books_n = interactions_with_text['user_id'].n_unique()

print(f"Nodes. Users with the text: {users_n:_}, Books with the text: {books_n:_}. Total: {users_n + books_n:_}")
print(f"Edges. previous size: {initial_size:_}, Current size: {interactions_with_text.shape[0]:_}, ")
print(f"Time Taken: {(time.time() - start_time)/60:.2f} minutes.")
print("\n")

del descriptions, reviews

def construct_graph(interactions, users, books):
    """
    Output a weighted bipartite graph.
    """
    
    users = users.sort('user_id_hashed')
    user_ids = users['user_id_hashed'].to_list()
    user_genres = users['genre'].to_list()

    books = books.sort('book_id_hashed')
    book_ids = books['book_id_hashed'].to_list()
    book_genres = books['genre'].to_list()

    edges = interactions.select('user_id_hashed', 'book_id_hashed').rows()
    ratings = interactions['rating'].to_list()

    # Create igraph Graph
    g = ig.Graph(edges=edges, directed=False)

    # # Set vertex attributes
    g.vs['names'] = user_ids + book_ids 
    g.vs['type'] = [0]*len(user_ids) + [1]*len(book_ids)
    g.vs['genre'] = user_genres + book_genres
    g.es['weight'] = ratings

    print(f"Graph has {g.vcount()} vertices and {g.ecount()} edges")
    print(f"Graph is bipartite: {g.is_bipartite()}")

    return g


### First, we create a graph with the only purpose to compute the coreness condition on the review_graph


print('REVIEW GRAPH CREATION')

users = users.sort('user_id_hashed')
books = books.sort('book_id_hashed')
g = construct_graph(interactions_with_text, users, books)
print(f"Graph created. Time taken {(time.time() - start_time)/60:.2f} minutes.")

del interactions_with_text

## COMPUTE THE CORENNESS
review_coreness = g.coreness()

print(f"Coreness computed. Time taken {(time.time() - start_time)/60:.2f} minutes.")
print(f"Review coreness computed. This information will be added to the whole graph")


## Create a iGraph

print('GRAPH CREATION')
users = users.sort('user_id_hashed')
books = books.sort('book_id_hashed')
g = construct_graph(interactions, users, books)
print(f"Graph created. Time taken {(time.time() - start_time)/60:.2f} minutes.")


## COMPUTE THE CORENNESS
cor = g.coreness()
g.vs['coreness'] = cor
g.vs['review_coreness'] = review_coreness # NEW, ADD REVIEW CORENESS DEFINED PREVIOUSLY
print(f"Coreness computed. Time taken {(time.time() - start_time)/60:.2f} minutes.")

# print(f"Cor: {len(cor)}")
# print(f"Cor: {len(review_coreness)}")
# print(f"User: {users.shape}")
# print(f"Books: {books.shape}")

# Add this information to my dataframes
# Graph coreness
split_point = users.shape[0]
users_cor, books_cor = cor[:split_point], cor[split_point:]

# Degree
degrees = g.degree()
users_deg, books_deg = degrees[:split_point], degrees[split_point:]

# NEW, REVIEW CORENESS
users_rev_cor, books_rev_cor = review_coreness[:split_point], review_coreness[split_point:]

print('Adding new information to the dataframes')

users = users.with_columns(
    pl.Series("coreness", users_cor),
    pl.Series('degree', users_deg),
    pl.Series("review_coreness", users_rev_cor)
)

books = books.with_columns(
    pl.Series("coreness", books_cor),
    pl.Series('degree', books_deg),
    pl.Series("review_coreness", books_rev_cor)
)

## Sanity check
with pl.Config(tbl_cols=-1):
    print(books.sort('degree', descending = True).head(5))



### Filter out the isolated nodes

isolated = [v.index for v in g.vs if g.degree(v) == 0]
print(f"There are {len(isolated)} isolated nodes")
g.delete_vertices(isolated)
print(f"Final statistics: {g.vcount()} vertices and {g.ecount()} edges")


### Chech the subgraph with at least 3 coreness vs 3 review_coreness
subg = g.vs.select(coreness_ge = 3)
subg = g.induced_subgraph(subg)
print(f"Subgraph with 3 coreness is bipartite: {subg.is_bipartite()}, has {subg.vcount()} vertices and {subg.ecount()} edges")

subg = g.vs.select(review_coreness_ge = 3)
subg = g.induced_subgraph(subg)
n_user = len(subg.vs.select(type_eq=0))
n_book = len(subg.vs.select(type_eq=1))
print(f"Subgraph with 3 review coreness is bipartite: {subg.is_bipartite()}, has {subg.vcount()} vertices with {n_user} users and {n_book} books, and {subg.ecount()} edges")



#### SAMPLE ALSO TEXT
descriptions = pl.read_parquet(os.path.join(DIR, "data_text/descriptions_filtered.parquet"),)
descriptions = descriptions.join(books[['book_id']], on = 'book_id')
reviews = pl.read_parquet(os.path.join(DIR, "data_text/reviews_filtered.parquet"),)
reviews = reviews.join(interactions[['book_id','user_id']], on = ['book_id', 'user_id'])
embeddings_descriptions = pl.read_parquet(os.path.join(DIR, "data_text/embeddings_descriptions_sbert_pt.parquet"))
embeddings_descriptions = embeddings_descriptions.join(descriptions[['book_id']], on = 'book_id')
embeddings_reviews = pl.read_parquet(os.path.join(DIR, "data_text/embeddings_reviews_sbert_pt.parquet"))
embeddings_reviews = embeddings_reviews.join(reviews[['book_id', 'user_id']], on = ['book_id', 'user_id'])

print(f"Obtained the sample of the textual data successfully")

## SAVE MY GRAPH and MY NEW DATAFRAMES

print('Saving..')

g.write(os.path.join(OUTDIR, f"graph.graphml"))
users.write_parquet(os.path.join(OUTDIR, "users_filtered.parquet"))
books.write_parquet(os.path.join(OUTDIR, "books_filtered.parquet"))
interactions.write_parquet(os.path.join(OUTDIR, "interactions.parquet"))
descriptions.write_parquet(os.path.join(OUTDIR, "descriptions_filtered.parquet"))
reviews.write_parquet(os.path.join(OUTDIR, "reviews_filtered.parquet"))
embeddings_descriptions.write_parquet(os.path.join(OUTDIR, "embeddings_descriptions_sbert_pt.parquet"))
embeddings_reviews.write_parquet(os.path.join(OUTDIR, "embeddings_reviews_sbert_pt.parquet"))

print('Done')