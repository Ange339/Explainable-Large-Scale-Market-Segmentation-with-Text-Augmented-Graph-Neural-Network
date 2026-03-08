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



# Global settings
n_rows = None
min_length = 10
min_tokens = 5
k = 3 #Sample k
conf_score = 0.5


#################### REVIEW ####################

start_time = time.time()

# Load reviews
print("Loading reviews...")
book_reviews = pl.read_parquet("data_cleaning/reviews_with_language.parquet", n_rows = n_rows)

book_reviews = book_reviews.with_columns(
    pl.when(pl.col('language') == 'eng').then(1).otherwise(0).alias('is_english'),
    (pl.col('review_length') + 1).log10().alias('log_review_length'),
    (pl.col('n_tokens') + 1).log10().alias('log_n_tokens')
)
print(f"Loaded {book_reviews.shape[0]} reviews in {(time.time() - start_time)/60:.2f} minutes.")
print("\n\n")


# Statistics
print("Review statistics:")
print(book_reviews.select(['review_length', 'n_tokens','language_confidence']).describe())
print("\n")

review_length = book_reviews['review_length'].to_numpy()
n_tokens = book_reviews['n_tokens'].to_numpy()

n_unique_books = book_reviews['book_id'].n_unique()
n_unique_users = book_reviews['user_id'].n_unique()
missing_values = book_reviews.filter(pl.col('review_length') == 0).shape[0]
print(f"Number of unique books: {n_unique_books}")
print(f"Number of unique users: {n_unique_users}")
print(f"Missing values: {missing_values}")
print(f"Review length mean: {review_length.mean():.2f}, std: {review_length.std():.2f}, min: {review_length.min()}, max: {review_length.max()}")
print(f"Number of reviews with length at least {min_length}: {np.sum(review_length > min_length)} ({np.sum(review_length > min_length)/book_reviews.shape[0]*100:.2f}%)")
print(f"Token count mean: {n_tokens.mean():.2f}, std: {n_tokens.std():.2f}, min: {n_tokens.min()}, max: {n_tokens.max()}")
print(f"Number of reviews with token count at least {min_tokens}: {np.sum(n_tokens > min_tokens)} ({np.sum(n_tokens > min_tokens)/book_reviews.shape[0]*100:.2f}%)")
print("\n\n")

# Plot distributions
# Normal
f, axes = plt.subplots(2, 2)
f.set_size_inches(15, 10)

sns.histplot(book_reviews, x = 'review_length', 
            bins=100, kde=True, ax=axes[0, 0], hue='is_english', multiple='stack')
axes[0, 0].set_title('Distribution of Book Review Lengths')
axes[0, 0].set_xlabel('Review Length (characters)')
axes[0, 0].set_ylabel('Frequency')

sns.histplot(book_reviews.filter(book_reviews['review_length'] >= min_length), x = 'review_length', 
            bins=100, kde=True, ax=axes[0, 1], hue='is_english', multiple='stack', )
axes[0, 1].set_title(f'Distribution of Book Review Lengths (More than {min_length} characters)')
axes[0, 1].set_xlabel('Review Length (characters)')
axes[0, 1].set_ylabel('Frequency')

sns.histplot(book_reviews, x='n_tokens', bins=100, kde=True, ax=axes[1, 0], hue='is_english', multiple='stack')
axes[1, 0].set_title('Distribution of Book Token Counts')
axes[1, 0].set_xlabel('Token Count')
axes[1, 0].set_ylabel('Frequency')

sns.histplot(book_reviews.filter(book_reviews['n_tokens'] >= min_tokens), x='n_tokens', bins=100, kde=True, ax=axes[1, 1], hue='is_english', multiple='stack')
axes[1, 1].set_title(f'Distribution of Book Token Counts (More than {min_tokens} tokens)')
axes[1, 1].set_xlabel('Token Count')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.suptitle("Review Length and Token Count Distributions", fontsize="x-large", y=1.02)
plt.savefig('data_cleaning/plot/review_length_and_token_count_distributions.png', dpi=300)
print(f"Normal plots processed and saved in {(time.time() - start_time)/60:.2f} minutes.")

# Log plots
print("Processing log plots...")
f_log, axes_log = plt.subplots(2, 2)
f_log.set_size_inches(15, 10)

sns.histplot(book_reviews, x='log_review_length',
             bins=100, kde=True, ax=axes_log[0, 0], hue='is_english', multiple='stack')
axes_log[0, 0].set_title('Log-Distribution of Book Review Lengths')
axes_log[0, 0].set_xlabel('Log10(Review Length + 1)')
axes_log[0, 0].set_ylabel('Frequency')

sns.histplot(book_reviews.filter(pl.col("review_length") >= min_length), x='log_review_length',
             bins=100, kde=True, ax=axes_log[0, 1], hue='is_english', multiple='stack')
axes_log[0, 1].set_title(f'Log-Distribution of Book Review Lengths (More than {min_length} characters)')
axes_log[0, 1].set_xlabel('Log10(Review Length + 1)')
axes_log[0, 1].set_ylabel('Frequency')

sns.histplot(book_reviews, x='log_n_tokens',
             bins=100, kde=True, ax=axes_log[1, 0], hue='is_english', multiple='stack')
axes_log[1, 0].set_title('Log-Distribution of Book Token Counts')
axes_log[1, 0].set_xlabel('Log10(Token Count + 1)')
axes_log[1, 0].set_ylabel('Frequency')

sns.histplot(book_reviews.filter(pl.col("n_tokens") >= min_tokens), x='log_n_tokens',
             bins=100, kde=True, ax=axes_log[1, 1], hue='is_english', multiple='stack')
axes_log[1, 1].set_title(f'Log-Distribution of Book Token Counts (More than {min_tokens} tokens)')
axes_log[1, 1].set_xlabel('Log10(Token Count + 1)')
axes_log[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.suptitle('Log-Transformed Review Length and Token Count Distributions', y=1.02)
plt.savefig('data_cleaning/plot/review_length_and_token_count_log_distributions.png', dpi=300)
print(f"Log plots processed and saved in {(time.time() - start_time)/60:.2f} minutes.\n\n")

# Language detection statistics
print("Review language statistics...")
f, axes = plt.subplots(1, 2)
f.set_size_inches(15, 5)

sns.histplot(book_reviews, x='language_confidence',
             bins=20, hue='is_english', multiple='stack', ax=axes[0])
axes[0].set_title('Distribution of Language Confidence Scores')
axes[0].set_xlabel('Language Confidence')
axes[0].set_ylabel('Frequency')

sns.histplot(book_reviews.filter(pl.col("language_confidence") <= 0.8), x='language_confidence',
             bins=20, hue='is_english', multiple='stack', ax=axes[1])
axes[1].set_title('Distribution of Language Confidence Scores (<= 0.8)')
axes[1].set_xlabel('Language Confidence')
axes[1].set_ylabel('Frequency')

plt.savefig('data_cleaning/plot/review_language_confidence_distribution.png', dpi=300)
print(f"Language detection statistics processed and saved in {(time.time() - start_time)/60:.2f} minutes.\n\n")


# SAMPLING
print("Highly confident Reviews:")
pprint(book_reviews.filter(pl.col('language_confidence') >= conf_score, pl.col('is_english') == 1).select(['book_review', 'language','language_confidence']).sample(n=k).to_dicts())
pprint(book_reviews.filter(pl.col('language_confidence') >= conf_score, pl.col('is_english') == 0).select(['book_review', 'language','language_confidence']).sample(n=k).to_dicts())

print("\n\n")

print("Low confidence Reviews:")
pprint(book_reviews.filter(pl.col('language_confidence') < conf_score, pl.col('is_english') == 1).select(['book_review', 'language','language_confidence']).sample(n=k).to_dicts())
pprint(book_reviews.filter(pl.col('language_confidence') < conf_score, pl.col('is_english') == 0).select(['book_review', 'language','language_confidence']).sample(n=k).to_dicts())

print("\n\n")

english_texts = book_reviews.filter(pl.col('is_english') == 1)

for conf_level in range(20,101,20):
    print(f"English reviews with confidence level {conf_level - 20}-{conf_level}:")
    conf_level /= 100
    print(english_texts.filter(pl.col('language_confidence').is_between(conf_level - 0.2, conf_level, closed = 'right'))['book_review'].sample(n=k).to_list()[0])
    print("\n")

print(f"Sampling completed in {(time.time() - start_time)/60:.2f} minutes.")
print(f"Reviews done")
print("\n\n")
print("*"*50)
del book_reviews, english_texts, review_length, n_tokens, n_unique_books, n_unique_users, missing_values


#################### DESCRIPTION ####################
start_time = time.time()
print("Loading book descriptions...")
book_descriptions = pl.read_parquet("data_cleaning/descriptions_with_language.parquet", n_rows = n_rows)

book_descriptions = book_descriptions.with_columns(
    pl.when(pl.col('language') == 'eng').then(1).otherwise(0).alias('is_english'),
    (pl.col('description_length') + 1).log10().alias('log_description_length'),
    (pl.col('n_tokens') + 1).log10().alias('log_n_tokens')
)

print(f"Loaded {book_descriptions.shape[0]} descriptions in {(time.time() - start_time)/60:.2f} minutes.\n\n")

# Statistics
print("Description statistics:")
print(book_descriptions.select(['description_length', 'n_tokens','language_confidence']).describe())
print("\n")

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
print("\n\n")

# Plot distributions
f, axes = plt.subplots(2, 2)
f.set_size_inches(15, 10)

sns.histplot(book_descriptions, x = 'description_length', 
            bins=100, kde=True, ax=axes[0, 0], hue='is_english', multiple='stack')
axes[0, 0].set_title('Distribution of Book Description Lengths')
axes[0, 0].set_xlabel('Description Length (characters)')
axes[0, 0].set_ylabel('Frequency')

sns.histplot(book_descriptions.filter(book_descriptions['description_length'] >= min_length), x = 'description_length', 
            bins=100, kde=True, ax=axes[0, 1], hue='is_english', multiple='stack')
axes[0, 1].set_title(f'Distribution of Book Description Lengths (More than {min_length} characters)')
axes[0, 1].set_xlabel('Description Length (characters)')
axes[0, 1].set_ylabel('Frequency')

sns.histplot(book_descriptions, x='n_tokens', bins=100, kde=True, ax=axes[1, 0], hue='is_english', multiple='stack')
axes[1, 0].set_title('Distribution of Book Description Token Counts')
axes[1, 0].set_xlabel('Token Count')
axes[1, 0].set_ylabel('Frequency')

sns.histplot(book_descriptions.filter(book_descriptions['n_tokens'] >= min_tokens), x='n_tokens', bins=100, kde=True, ax=axes[1, 1], hue='is_english', multiple='stack')
axes[1, 1].set_title(f'Distribution of Book Description Token Counts (More than {min_tokens} tokens)')
axes[1, 1].set_xlabel('Token Count')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.suptitle("Description Length and Token Count Distributions", fontsize="x-large", y=1.02)
plt.savefig('data_cleaning/plot/description_length_and_token_count_distributions.png', dpi=300)
print(f"Normal plots processed and saved in {(time.time() - start_time)/60:.2f} minutes.")

# Log plots
print("Processing log plots...")
f_log, axes_log = plt.subplots(2, 2)
f_log.set_size_inches(15, 10)

sns.histplot(book_descriptions, x='log_description_length',
             bins=100, kde=True, ax=axes_log[0, 0], hue='is_english', multiple='stack')
axes_log[0, 0].set_title('Log-Distribution of Book Description Lengths')
axes_log[0, 0].set_xlabel('Log10(Description Length + 1)')
axes_log[0, 0].set_ylabel('Frequency')

sns.histplot(book_descriptions.filter(pl.col("description_length") >= min_length), x='log_description_length',
             bins=100, kde=True, ax=axes_log[0, 1], hue='is_english', multiple='stack')
axes_log[0, 1].set_title(f'Log-Distribution of Book Description Lengths (More than {min_length} characters)')
axes_log[0, 1].set_xlabel('Log10(Description Length + 1)')
axes_log[0, 1].set_ylabel('Frequency')

sns.histplot(book_descriptions, x='log_n_tokens',
             bins=100, kde=True, ax=axes_log[1, 0], hue='is_english', multiple='stack')
axes_log[1, 0].set_title('Log-Distribution of Book Description Token Counts')
axes_log[1, 0].set_xlabel('Log10(Token Count + 1)')
axes_log[1, 0].set_ylabel('Frequency')

sns.histplot(book_descriptions.filter(pl.col("n_tokens") >= min_tokens), x='log_n_tokens',
             bins=100, kde=True, ax=axes_log[1, 1], hue='is_english', multiple='stack')
axes_log[1, 1].set_title(f'Log-Distribution of Book Description Token Counts (More than {min_tokens} tokens)')
axes_log[1, 1].set_xlabel('Log10(Token Count + 1)')
axes_log[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.suptitle('Log-Transformed Description Length and Token Count Distributions', y=1.02)
plt.savefig('data_cleaning/plot/description_length_and_token_count_log_distributions.png', dpi=300)
print(f"Log plots processed and saved in {(time.time() - start_time)/60:.2f} minutes.\n\n")

# Language detection statistics
print("Description language statistics...")
f, axes = plt.subplots(1, 2)
f.set_size_inches(15, 5)

sns.histplot(book_descriptions, x='language_confidence',
             bins=20, hue='is_english', multiple='stack', ax=axes[0])
axes[0].set_title('Distribution of Description Language Confidence Scores')
axes[0].set_xlabel('Language Confidence')
axes[0].set_ylabel('Frequency')

sns.histplot(book_descriptions.filter(pl.col("language_confidence") <= 0.8), x='language_confidence',
             bins=20, hue='is_english', multiple='stack', ax=axes[1])
axes[1].set_title('Distribution of Description Language Confidence Scores (<= 0.8)')
axes[1].set_xlabel('Language Confidence')
axes[1].set_ylabel('Frequency')

plt.savefig('data_cleaning/plot/description_language_confidence_distribution.png', dpi=300)
print(f"Language detection statistics processed and saved in {(time.time() - start_time)/60:.2f} minutes.\n\n")

# SAMPLING
print("Highly confident Descriptions:")
pprint(book_descriptions.filter(pl.col('language_confidence') >= conf_score, pl.col('is_english') == 1).select(['description', 'language','language_confidence']).sample(n=k).to_dicts())
pprint(book_descriptions.filter(pl.col('language_confidence') >= conf_score, pl.col('is_english') == 0).select(['description', 'language','language_confidence']).sample(n=k).to_dicts())

print("\n\n")

print("Low confidence Descriptions:")
pprint(book_descriptions.filter(pl.col('language_confidence') < conf_score, pl.col('is_english') == 1).select(['description', 'language','language_confidence']).sample(n=k).to_dicts())
pprint(book_descriptions.filter(pl.col('language_confidence') < conf_score, pl.col('is_english') == 0).select(['description', 'language','language_confidence']).sample(n=k).to_dicts())

print("\n\n")

english_descriptions = book_descriptions.filter(pl.col('is_english') == 1)

for conf_level in range(20,101,20):
    print(f"English descriptions with confidence level {conf_level - 20}-{conf_level}:")
    conf_level /= 100
    print(english_descriptions.filter(pl.col('language_confidence').is_between(conf_level - 0.2, conf_level, closed = 'right'))['description'].sample(n=k).to_list()[0])
    print("\n")

print(f"Sampling completed in {(time.time() - start_time)/60:.2f} minutes.")
print(f"Descriptions done")