"""
Create a file with all the interactions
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


head = 500
DIR = "data"
gr_DIR = 'gr_data_original'
start_time = time.time()
filename = os.path.join(gr_DIR, "book_shelves/goodreads_interactions_dedup.json.gz")


def load_file(file_name, head = 500):
    count = 0
    data = []
    with gzip.open(file_name) as fin:
        for l in fin:
            count += 1
            d = json.loads(l)

            try:
                user_id = d['user_id']
                book_id = d['book_id']
                rating = d['rating']
                is_read = d['is_read']
                date_added = d['date_added']
                date_updated = d['date_updated']
                read_at = d['read_at']
                started_at = d['started_at']

            except KeyError as k:
                print(f"KeyError: {k} in line {count}")
                continue

            data.append((user_id, book_id, rating, is_read, date_added, date_updated, read_at, started_at))

            # Early break
            if (head is not None) and (count > head):
                break
            if count % 1000000 == 0:
                print(f"Processed {count} lines, time elapsed: {(time.time() - start_time)/60:.2f} minutes")
    return data


print(f"Loading interactions (edges) from {filename}...")
schema = ['user_id', 'book_id', 'rating', 'is_read', 'date_added', 'date_updated', 'read_at', 'started_at']
data = load_file(filename, head)
interactions = pl.DataFrame(data, schema=schema, orient='row')
interactions = interactions.with_columns(
    pl.col('book_id').cast(pl.Int64)
)
print(f"Loaded {interactions.shape[0]} interactions in {(time.time() - start_time)/60:.2f} minutes.")


'Tue Oct 17 09:40:11 -0700 2017'

# Change the date format

print('Before the date cleaning')
with pl.Config(tbl_cols=-1):
    print(interactions.head())


date_variables = ["date_added", "date_updated", "read_at", "started_at"]

interactions = interactions.with_columns(
    *[pl.col(col).str.strptime(pl.Date, "%a %b %d %H:%M:%S %z %Y", strict=False) for col in date_variables]
)


print("After the date cleaning")
with pl.Config(tbl_cols=-1):
    print(interactions.head())

for col in date_variables:
    print(f"Missing date for {col}: {interactions[col].is_null().sum()}")



# Save file
interactions.write(os.path.join(DIR, "interactions.parquet"))

print(f"Memory usage: {interactions.estimated_size(unit = 'gb')}")
