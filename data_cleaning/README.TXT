Data cleaning methods:

1. load_interactions --> interactions.parquet
2. book_genres --> book_genres.parquet
3. language_detection_descrition & language_detection_reviews --> descriptions.parquet, reviews.parquet
4. NEW filter_interactions_date select a subset by years --> interactions_filtered.parquet
5. language_filtering --> filter the language by conditoons --> descriptions % reviews filtered.parquet

6. Data_users_book create dataframes about users and books --> interactions_hashed, user, books parquet 
7. data_graph_filtering, create the graph --> graph, user_filt, book_filt parquet