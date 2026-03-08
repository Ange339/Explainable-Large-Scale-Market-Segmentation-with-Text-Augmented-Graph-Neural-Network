# Version Log
# 2026-01-14: Initial version created.

import gzip
import json
import re
import os
import sys
from pprint import pprint
import time
from collections import Counter

import numpy as np
import pandas as pd
import polars as pl

import matplotlib.pyplot as plt
import seaborn as sns

#%env NX_CUGRAPH_AUTOCONFIG=True
import networkx as nx
from networkx.algorithms import bipartite, community
nx.config.warnings_to_ignore.add("cache")

import igraph as ig

import logging

#####
ISDEBUG = True
COMPUTECLUSTERING = False
SAMPLECOMPUTECLUSTERING = True
DIR = './data'
SAVE_DIR = './text_processing'
#####

logger = logging.getLogger("review_graph")
loggingLevel = logging.INFO if not ISDEBUG else logging.DEBUG
logger.setLevel(loggingLevel)
file_handler = logging.FileHandler(f"./text_processing/review_graph_{time.strftime('%Y%m%d_%H%M%S')}.log")
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s"
)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

################################################
### Load Data
################################################
n_rows = None #if not ISDEBUG else 50000
filename = os.path.join(DIR, 'data_text/reviews_filtered.parquet')
interactions = pl.read_parquet(filename, n_rows = n_rows)
## Hash IDs
users = interactions.select('user_id').unique().sort('user_id').with_columns(
    pl.col('user_id').rank(method="ordinal").cast(pl.Int64).alias('user_id_hashed')
)
books = interactions.select('book_id').unique().sort('book_id').with_columns(
    (pl.col('book_id').rank(method="ordinal") + users['user_id_hashed'].max()).cast(pl.Int64).alias('book_id_hashed')
)

interactions = interactions.join(users, on = 'user_id').join(books, on = 'book_id')


logger.debug(f"The first interaction started at date: {interactions['date_added'].min()}")
logger.debug(f"Number of unique users: {interactions['user_id_hashed'].n_unique():_}")
logger.debug(f"Number of unique books: {interactions['book_id_hashed'].n_unique():_}")
logger.debug(f"Number of edges: {len(interactions):_}")


# ################################################
# ### Build Graph
# ################################################
users = users.sort('user_id_hashed')
user_ids = users['user_id_hashed'].to_list()

books = books.sort('book_id_hashed')
book_ids = books['book_id_hashed'].to_list()

edges = interactions.select('user_id_hashed', 'book_id_hashed').rows()

# Create igraph Graph
g = ig.Graph(edges=edges, directed=False)

# # Set vertex attributes
g.vs['names'] = user_ids + book_ids
g.vs['type'] = [0]*len(user_ids) + [1]*len(book_ids)

logger.info(f"Graph has {g.vcount()} vertices and {g.ecount()} edges")
logger.info(f"Graph is bipartite: {g.is_bipartite()}")

#################################################
### STATISTICS
#################################################

### Numebr of users, books, edges
graph_order = g.vcount()

c = Counter(g.vs['type'])
user_order = c[0]
book_order = c[1]
graph_size = g.ecount()

logger.info(f"\nGraph order: {graph_order},\nUser order: {user_order},\nBook order: {book_order},\nGraph size: {graph_size}")

### BIPARTITE Density
bipartite_density = graph_size / (user_order * book_order)
logger.info(f"Graph bipartite density: {bipartite_density:.10f}")


### BIPARTITE Clustering Coefficient
# Adapted from NetworkX
# https://networkx.org/documentation/stable/_modules/networkx/algorithms/bipartite/cluster.html#latapy_clustering
def cc_jacard(nu: set, nv: set) -> float:
    if len(nu | nv) == 0:
        return 0.0
    return len(nu & nv) / len(nu | nv)

def latapy_cc(g):
    ## Precompute neighbors sets
    neigh = {v.index: set(g.neighbors(v.index)) for v in g.vs}
    ccs_users = {}
    ccs_books = {}
    i = 0
    for v in g.vs:
        cc = 0.0
        nbrs2 = set()
        for u in neigh[v.index]:
            nbrs2.update(neigh[u])
        nbrs2.discard(v.index)
        for u in nbrs2:
            neighbors_u = neigh[u]
            neighbors_v = neigh[v.index]
            cc += cc_jacard(neighbors_u, neighbors_v)
        if cc > 0.0:  # len(nbrs2)>0
            cc /= len(nbrs2)
        ccs_users[v.index] = cc if v['type'] == 0 else ccs_books.setdefault(v.index, cc)
        i += 1
        if i % 20000 == 0:
            logger.debug(f"Computed clustering coefficient for {i} nodes")
    logger.debug(f"Clustering Coefficients sample users: {list(ccs_users.items())[:10]}")
    logger.debug(f"Clustering Coefficients sample books: {list(ccs_books.items())[:10]}")
    return (ccs_users, ccs_books)

def bipartite_clustering_coefficient(g):
    if SAMPLECOMPUTECLUSTERING:
        sample_size = min(50000, g.vcount())
        sample_users_ids = np.random.choice([user.index for user in g.vs if user['type'] == 0], size=sample_size, replace=False)
        sample_books_ids = np.random.choice([book.index for book in g.vs if book['type'] == 1], size=sample_size*3, replace=False)
        sample_ids = np.concatenate([sample_users_ids, sample_books_ids])
        g_sample = g.subgraph(sample_ids)
        logger.debug(f"Sampled graph for clustering coefficient with {sum(1 for v in g_sample.vs if v.degree() > 0)} vertices and {g_sample.ecount()} edges")
        ccs_users, ccs_books = latapy_cc(g_sample)
    else:
        ccs_users, ccs_books = latapy_cc(g)
    ccs_users_mean = np.mean(list(ccs_users.values()))
    ccs_books_mean = np.mean(list(ccs_books.values()))
    n_users = len(ccs_users)
    n_books = len(ccs_books)
    ccs_graph = (n_users * ccs_users_mean + n_books * ccs_books_mean) / (n_users + n_books)
    return ccs_graph, ccs_users_mean, ccs_books_mean

if COMPUTECLUSTERING:
    bcc_graph, bcc_users, bcc_books = bipartite_clustering_coefficient(g)
    logger.info(f"Bipartite Clustering Coefficient - Graph: {bcc_graph:.6f}, Users: {bcc_users:.6f}, Books: {bcc_books:.6f}")
else:
    logger.info("Bipartite Clustering Coefficient computation skipped.")


#################################################
### DISTRIBUTIONS
#################################################

### Degree Distribution
user_degree = np.array(g.degree(user_ids))
users = users.with_columns(
    pl.lit(user_degree).alias('degree')
)
book_degree = np.array(g.degree(book_ids))
books = books.with_columns(
    pl.lit(book_degree).alias('degree')
)


k = 10
logger.info(f"User Statistics: MEAN {user_degree.mean()}, MEDIAN {np.median(user_degree)}, MAX {user_degree.max()}, MIN {user_degree.min()}, STD {user_degree.std()}")
logger.info(f"Number of Users with at least {k} connections: {np.sum(user_degree >= k)} out of {len(user_degree)}")
logger.info(f"Book Statistics: MEAN {book_degree.mean()}, MEDIAN {np.median(book_degree)}, MAX {book_degree.max()}, MIN {book_degree.min()}, STD {book_degree.std()}")
logger.info(f"Number of Books with at least {k} connections: {np.sum(book_degree >= k)} out of {len(book_degree)}")

# Number and example of isolated nodes
logger.info("Isolated Nodes:")
logger.info(users.filter(pl.col('degree') == 0)) #We can safely ignore them
logger.info(books.filter(pl.col('degree') == 0)) #We can safely ignore them

# Examples of top 10 books
logger.info(books.sort('degree', descending = True).head(10))

# Degree Distribution Plot
users_degree_aggr = users['degree'].value_counts()
book_degree_aggr = books['degree'].value_counts()
# Avoid log 0 error
users_degree_aggr = users_degree_aggr.filter(pl.col('degree') > 0)
book_degree_aggr = book_degree_aggr.filter(pl.col('degree') > 0)

## Normalization ##
users_degree_aggr = users_degree_aggr.with_columns(
    count = pl.col('count') / users_degree_aggr['count'].sum()
)

book_degree_aggr = book_degree_aggr.with_columns(
    count = pl.col('count') / book_degree_aggr['count'].sum()
)
## Degree distribution: Linear plot
fig, axes = plt.subplots(1, 2, figsize=(10, 6))
axes[0].scatter(users_degree_aggr['degree'], users_degree_aggr['count'], alpha=0.5, s=2, color='blue', label='User')
axes[0].set_title('User')

axes[1].scatter(book_degree_aggr['degree'], book_degree_aggr['count'], alpha=0.5, s=2, color='red', label='Book')
axes[1].set_title('Book')

fig.supxlabel('Degree')
fig.supylabel('Probability')
fig.suptitle('Review Graph Degree Distributions')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/review_degree_distributions_linear_{time.strftime("%Y%m%d_%H%M%S")}.png')

## Degree distribution: Log-Log plot
fig, axes = plt.subplots(1, 2, figsize=(10, 6))

axes[0].scatter(users_degree_aggr['degree'], users_degree_aggr['count'], alpha=0.5, s=2, color='blue', label='User')
axes[0].set_title('User')
axes[0].set_xscale("log", base=10)
axes[0].set_yscale("log", base=10)

axes[1].scatter(book_degree_aggr['degree'], book_degree_aggr['count'], alpha=0.5, s=2, color='red', label='Book')
axes[1].set_title('Book')
axes[1].set_xscale("log", base=10)
axes[1].set_yscale("log", base=10)

fig.supxlabel('Log-Degree')
fig.supylabel('Log-Probability')
fig.suptitle('Review Graph Log-Log Degree Distributions')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/review_degree_distributions_loglog_{time.strftime("%Y%m%d_%H%M%S")}.png')


############################
## CORE DISTRIBUTION
############################
review_coreness = g.coreness()
g.vs['coreness'] = review_coreness
logger.info(f"Coreness computed.")

user_core = np.array(g.vs.select([v.index for v in g.vs if v['type'] == 0])['coreness'])
users = pl.DataFrame(user_core, schema=['coreness'])
book_core = np.array(g.vs.select([v.index for v in g.vs if v['type'] == 1])['coreness'])
books = pl.DataFrame(book_core, schema=['coreness'])

logger.info(f"User Core Statistics: MEAN {user_core.mean()}, MEDIAN {np.median(user_core)}, MAX {user_core.max()}, MIN {user_core.min()}, STD {user_core.std()}")
logger.info(f"Book Core Statistics: MEAN {book_core.mean()}, MEDIAN {np.median(book_core)}, MAX {book_core.max()}, MIN {book_core.min()}, STD {book_core.std()}")

# Examples of top 10 books by coreness
logger.info(books.sort('coreness', descending = True).head(10))

# Core Distribution Plot
user_core_aggr = users['coreness'].value_counts()
book_core_aggr = books['coreness'].value_counts()
## Normalization ##
user_core_aggr = user_core_aggr.with_columns(
    count = pl.col('count') / user_core_aggr['count'].sum()
)

book_core_aggr = book_core_aggr.with_columns(
    count = pl.col('count') / book_core_aggr['count'].sum()
)

## Linear plot
fig, axes = plt.subplots(1, 2, figsize=(10, 6))
axes[0].scatter(user_core_aggr['coreness'], user_core_aggr['count'], alpha=0.5, s=2, color='blue', label='User')
axes[0].set_title('User')

axes[1].scatter(book_core_aggr['coreness'], book_core_aggr['count'], alpha=0.5, s=2, color='red', label='Book')
axes[1].set_title('Book')

fig.supxlabel('Coreness')
fig.supylabel('Probability')
fig.suptitle('Review Graph Core Distributions')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/review_core_distributions_linear_{time.strftime("%Y%m%d_%H%M%S")}.png')

## Degree distribution: Log-Log plot
fig, axes = plt.subplots(1, 2, figsize=(10, 6))

axes[0].scatter(user_core_aggr['coreness'], user_core_aggr['count'], alpha=0.5, s=2, color='blue', label='User')
axes[0].set_title('User')
axes[0].set_xscale("log", base=10)
axes[0].set_yscale("log", base=10)

axes[1].scatter(book_core_aggr['coreness'], book_core_aggr['count'], alpha=0.5, s=2, color='red', label='Book')
axes[1].set_title('Book')
axes[1].set_xscale("log", base=10)
axes[1].set_yscale("log", base=10)

fig.supxlabel('Log-Coreness')
fig.supylabel('Log-Probability')
fig.suptitle('Review Graph Log-Log Coreness Distributions')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/review_core_distributions_loglog_{time.strftime("%Y%m%d_%H%M%S")}.png')

logger.info("Done")