"""
This script is used to detect the language of book reviews from a dataset.

Input: review.json
Output: review_with_language.parquet

"""

import gzip
import json
import re
import os
import sys
import time

import numpy as np
import pandas as pd
import polars as pl

import fasttext
from fasttext import tokenize
from huggingface_hub import hf_hub_download

import matplotlib.pyplot as plt
import seaborn as sns


####################

filename = 'data/meta_data/goodreads_books.json.gz'
plot_dir = 'data_cleaning/plot'
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)
head = None
start_time = time.time()

##### LOAD DESCRIPTIONS #####

def load_description(file_name, head = 500):
    """
    loads the reviews from a gzip file and returns a list of tuples containing book_id and description.
    """
    count = 0
    data = []
    with gzip.open(file_name) as fin:
        for l in fin:
            count += 1
            d = json.loads(l)

            try:
                book_id = d['book_id']
                description = d['description']
            except KeyError:
                print(f"KeyError: {k} in line {count}")
                continue
            
            data.append((book_id, description))

            # Early break
            if (head is not None) and (count > head):
                break
            if count % 100000 == 0:
                print(f"Processed {count} lines, time elapsed: {(time.time() - start_time)/60:.2f} minutes")
    return data

print(f"Loading descriptions from {filename}...")
rew_data = load_description(filename, head)
book_descriptions = pl.DataFrame(rew_data, schema=['book_id', 'description'], orient='row')

print(f"Loaded {book_descriptions.shape[0]} descriptions in {(time.time() - start_time)/60:.2f} minutes.")
print("\n"*3)


####### STATISTICS #######

print("Elaborating the file and text statistics...\n")

book_descriptions = book_descriptions.with_columns(
    pl.col('description').str.len_chars().alias('description_length'),
    pl.col('description').str.split(by = ' ').list.len().alias('n_tokens')
)

min_length = 10
min_tokens = 5
description_length = book_descriptions['description_length'].to_numpy()
n_tokens = book_descriptions['n_tokens'].to_numpy()

n_unique_books = book_descriptions['book_id'].n_unique()
missing_values = book_descriptions.filter(pl.col('description_length') == 0).shape[0]
print(f"Number of unique books: {n_unique_books}")
print(f"Missing values: {missing_values}")
print(f"Description length mean: {description_length.mean():.2f}, std: {description_length.std():.2f}, min: {description_length.min()}, max: {description_length.max()}")
print(f"Number of descriptions with length at least {min_length}: {np.sum(description_length > min_length)} ({np.sum(description_length > min_length)/book_descriptions.shape[0]*100:.2f}%)")
print(f"Token count mean: {n_tokens.mean():.2f}, std: {n_tokens.std():.2f}, min: {n_tokens.min()}, max: {n_tokens.max()}")
print(f"Number of descriptions with token count at least {min_tokens}: {np.sum(n_tokens > min_tokens)} ({np.sum(n_tokens > min_tokens)/book_descriptions.shape[0]*100:.2f}%)")
print("\n"*3)

f, axes = plt.subplots(2, 2)
f.set_size_inches(15, 10)

## Plotting the distributions of book description lengths and token counts
sns.histplot(description_length, bins=100, kde=True, ax=axes[0, 0])
axes[0, 0].set_title('Distribution of Book Description Lengths')
axes[0, 0].set_xlabel('Description Length (characters)')
axes[0, 0].set_ylabel('Frequency')

sns.histplot(description_length[description_length >= min_length], bins=100, kde=True, ax=axes[0, 1])
axes[0, 1].set_title(f'Distribution of Book Description Lengths (More than {min_length} characters)')
axes[0, 1].set_xlabel('Description Length (characters)')
axes[0, 1].set_ylabel('Frequency')

sns.histplot(n_tokens, bins=100, kde=True, ax=axes[1, 0])
axes[1, 0].set_title('Distribution of Book Token Counts')
axes[1, 0].set_xlabel('Token Count')
axes[1, 0].set_ylabel('Frequency')

sns.histplot(n_tokens[n_tokens >= min_tokens], bins=100, kde=True, ax=axes[1, 1])
axes[1, 1].set_title(f'Distribution of Book Token Counts (More than {min_tokens} tokens)')
axes[1, 1].set_xlabel('Token Count')
axes[1, 1].set_ylabel('Frequency')


plt.tight_layout()
plt.title('Description Length and Token Count Distributions')
plt.savefig(os.path.join(plot_dir, 'description_length_and_token_count_distribution.png'), dpi=300)


print(f"Plots saved.")
print(f"Statistics elaborated in {(time.time() - start_time)/60:.2f} minutes.\n\n")



######## LANGUAGE DETECTION #######

print(f"Starting the language detection process...\n")

book_descriptions = book_descriptions.with_columns(
    pl.col("description").str.replace_all(r'[\n\t]', ' ')
                .str.replace_all(r'\s+', ' ')
                .str.to_lowercase().alias("description_cleaned")
)

##### Load the FastText model for language identification ####
model_path = hf_hub_download(repo_id="facebook/fasttext-language-identification", filename="model.bin")
model = fasttext.load_model(model_path)

def predict_language(text):
    predictions = model.predict(text, k=1)
    return (predictions[0][0].split("_")[-2], predictions[1][0])


descriptions_cleaned = book_descriptions['description_cleaned'].to_list()

languages = []
scores = []
for i, description in enumerate(descriptions_cleaned):
    lang, confidence = predict_language(description)
    languages.append(lang)
    scores.append(confidence)
    if i % 100000 == 0:
        print(f"Processed {i} descriptions, time elapsed: {(time.time() - start_time)/60:.2f} minutes")

## Add the detected languages and their confidence scores to the DataFrame
book_descriptions = book_descriptions.with_columns(
    pl.Series('language', languages),
    pl.Series('language_confidence', scores)
)

n_english = book_descriptions.filter(pl.col('language') == 'eng').shape[0]
n_languages = book_descriptions['language'].n_unique()
print(f"Detected {n_languages} unique languages in the descriptions.")
print(f"Number of descriptions in English: {n_english} ({n_english/book_descriptions.shape[0]*100:.2f}%)\n")

print(f"Language detection completed in {(time.time() - start_time)/60:.2f} minutes.\n\n")

##### SAVE THE DATA #####
filename = 'data_cleaning/descriptions_with_language.parquet'
book_descriptions.write_parquet(filename)

print(f"Data saved.\n")

print('All done')