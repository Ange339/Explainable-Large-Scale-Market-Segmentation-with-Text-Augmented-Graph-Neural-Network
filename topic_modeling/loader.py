import torch
import numpy as np
import pandas as pd
import polars as pl
import igraph as ig
import spacy
import os

# os.environ["TOKENIZERS_PARALLELISM"] = "false"  # reduces tokenizer thread chaos

stopwords = {
    "like", "really", "just", "im", "ive", "oh", "okay", "yes", "well",
    "maybe", "honestly", "absolutely", "actually", "pretty",
    "would", "could", "should",
    "make", "made", "making",
    "get", "got", "getting",
    "use", "used", "using",
    "think", "know", "believe", "mean",
    "seem", "seems", "happen", "tell",
    "find", "look", "try",
    "thing", "things", "way", "lot", "kind", "bit", "point", "work",
    "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten",
    "time", "year", "years", "long",
    "goodread", "goodreads", "netgalley", "arc",
    "amazon", "barnes", "bookstore", "library",
    "exchange", "gift",
    "review", "overall", "definitely",
    "need", "wait", "start", "end",
    "say", "says", "said",
    "people", "person", "man",
    "book", "novel", "story", "character", "characters", "author", "authors",
    "series", "world", "life", "new", "favorite", "perfect",
    "sex", "sexy", "hot", "alert", "spoiler",
    'ending', 'long', 'though', 'although', 'seem',
    'star', 'stars', 'rating', 'ratings', 'review', 'reviews', 'recommend',
    "read", "reading", "listen", "listening", "watch", "watching",
    "follow", "understand", "require", "required",
    "love", "laugh","lol","quick","interesting","hard","good",
    "copy","receive","provide","publisher","publication",
    "times","york",
    "order","date","forward", "back", "front", "cover", "page", "pages",
    "want", "writing", "blog", "galley", "honest", "title", "reader", "twitter", "instagram",
    "save", "day", "image", "error", "issue", "problem", "help", "support", "contact",
    "bad", "chance", "second", "edition", "isbn", "copy",
    "write", "enjoy", "great", "bookworm", "available",
    "amazing",  "originally", "post", "print", "update",
    "half", "little", "sure", "different", "finish", "main",
    "friend", "guy", "beautiful", "heart",
    "scene", "moment", "old", "young", "real",
    "family", "mother", "writer", "human", "secret",
    "woman", "girl", "live", "leave", "meet", "change", "turn", "begin",
    "fall", "face", "set", "run", "bring"
}

### REMOVED
# "award","winner","bestseller","bestselling", "fun", "easy", "noble", "feel"

# torch.set_num_threads(1)
# torch.set_num_interop_threads(1)

N_TOPICS = 20

class DataLoader:
    def __init__(self, embedding_model, description_path, review_path, edge_list_path, id_map):
        self.embedding_model = embedding_model
        self.description_path = description_path
        self.review_path = review_path
        self.edge_list_path = edge_list_path
        self.id_map = id_map


    def load_embedding(self):
        # Implement data loading logic here
        user_embeddings, item_embeddings = torch.load(self.embedding_model).values()
        user_embeddings = user_embeddings.numpy()
        item_embeddings = item_embeddings.numpy()
        return user_embeddings, item_embeddings

    def load_review(self):
        reviews = None
        if self.review_path.endswith('.parquet'):
            reviews = pl.read_parquet(self.review_path)
        else:
            pass # Handle other formats if necessary

        return reviews

    def load_description(self):
        descriptions = None
        if self.description_path.endswith('.parquet'):
            descriptions = pl.read_parquet(self.description_path)
        else:
            pass # Handle other formats if necessary

        return descriptions

    def load_id_map(self):
        id_map = None
        if self.id_map.endswith('.parquet'):
            id_map = pl.read_parquet(self.id_map)
        elif self.id_map.endswith('.csv'):
            id_map = pl.read_csv(self.id_map)
        return id_map
    
    def load_edge_list(self):
        edge_list = None
        if self.edge_list_path.endswith('.parquet'):
            edge_list = pl.read_parquet(self.edge_list_path)
        elif self.edge_list_path.endswith('.csv'):
            edge_list = pl.read_csv(self.edge_list_path)
        return edge_list


# class PrepareGraph:
#     def __init__(self, users):
#         self.edge_list = edge_list
#         self.id_map = id_map
    
#     def build_graph(self):
#         graph = ig.Graph()



class PrepareDocuments:
    def __init__(self, reviews, descriptions, id_map, edge_list, useLemma = True):
        self.reviews = reviews
        self.descriptions = descriptions
        self.id_map = id_map
        self.edge_list = edge_list
        self.useLemma = useLemma

        self.user_id = self.id_map.filter(pl.col('type') == 'user').drop('type').rename({'id': 'user_id', 'new_id': 'mapped_user_id'})
        self.book_id = self.id_map.filter(pl.col('type') == 'book').drop('type').rename({'id': 'book_id', 'new_id': 'mapped_book_id'})

        self.user_id = self.user_id.with_columns(pl.col('user_id').cast(pl.String))
        self.book_id = self.book_id.with_columns(pl.col('book_id').cast(pl.String))

        self.reviews = self.reviews.with_columns(pl.col('user_id').cast(pl.String))
        self.reviews = self.reviews.with_columns(pl.col('book_id').cast(pl.String))

        self.descriptions = self.descriptions.with_columns(pl.col('book_id').cast(pl.String))

        self.edge_list = self.edge_list.select(['user_id', 'book_id'])
        self.edge_list = self.edge_list.with_columns(pl.col('user_id').cast(pl.String))
        self.edge_list = self.edge_list.with_columns(pl.col('book_id').cast(pl.String))
    
    def mergeMap(self):
        # Merge reviews and descriptions with id_map to get unified document representation
        self.reviews = self.reviews.filter(pl.col('filtered') == 1)
        self.descriptions = self.descriptions.filter(pl.col('filtered') == 1)

        merged_reviews = self.reviews.join(self.edge_list, on=['user_id', 'book_id'], how='inner') # Ensure only reviews present in edge_list are considered
        merged_reviews = merged_reviews.join(self.book_id, on = 'book_id', how='right').fill_null('').fill_nan('')
        merged_reviews = merged_reviews.join(self.user_id, on='user_id', how='right').fill_null('').fill_nan('')

        merged_descriptions = self.descriptions.join(self.book_id, on='book_id', how='inner')
        return merged_reviews, merged_descriptions

    def prepareUserDocuments(self, reviews):
        revColName = 'review_lemmas' if self.useLemma else 'book_review_cleaned'
        # Prepare user documents by aggregating reviews per user
        user_docs = reviews.group_by('mapped_user_id').agg(
            pl.col(revColName)
            # .shuffle().head(10) # Limit to 5 reviews per user to avoid bias
            .str.concat("\n").alias('document')
        ).select(['mapped_user_id', 'document'])

        return user_docs

    def prepareItemDocuments(self, reviews, descriptions, add_reviews=False):
        revColName = 'review_lemmas' if self.useLemma else 'book_review_cleaned'
        desColName = 'description_lemmas' if self.useLemma else 'description_cleaned'
        if not add_reviews:
            return descriptions.select([
                pl.col('mapped_book_id'),
                pl.col(desColName).alias('document')
            ])

        # Prepare item documents by aggregating reviews and descriptions per item
        item_reviews = reviews.group_by('mapped_book_id').agg(
            pl.col(revColName)
            .shuffle().head(5) # Limit to 5 reviews per book to avoid bias
            .str.concat("\n").alias(revColName)
        )
        item_docs = item_reviews.join(descriptions, on='mapped_book_id')
        item_docs = item_docs.with_columns(
            pl.concat_str([pl.col(revColName), pl.col(desColName)], separator='\n').alias('document')
        ).select(['mapped_book_id', 'document'])

        
        return item_docs


    def prepareTopicList(self, topic_model):
        topics = topic_model.get_topics()
        topic_list = []
        for topic_id, topic_words in topics.items():
            if topic_id == -1:
                continue  # Skip outlier topic
            topic_words_list = [str(word) for word, _ in topic_words[:max(len(topic_words), N_TOPICS)]]
            topic_list.append(topic_words_list)
        return topic_list

    def furtherCleaning(self, document):

        nlp = spacy.load('en_core_web_sm', disable=["ner", "parser", "textcat"])
        stop_words = nlp.Defaults.stop_words.union(stopwords)

        document_text = document['document'].to_list()
        document = document.drop('document')

        document_tokens = [
            [word for word in tokens.split() if word not in stop_words]
            for tokens in document_text
        ] 

        document_cleaned = [" ".join(tokens) for tokens in document_tokens]

        document = document.with_columns(
            pl.Series('document', document_cleaned)
        )
        
        return document

    # def furtherCleaning(self, document):
    #     stopwords = {
    #         "book", "read", "reading", "like", "love", "really",
    #         "just", "im", "ive", "time", "good", "great", "story",
    #         "one","two","three","four","five","six","seven","eight","nine","ten",
    #         "novel","character","characters","author","authors",
    #         "story","stories","plot","plots","page","pages",
    #         "said","say","says","one","two","three","also",
    #         "would","could","should","use","used","using",
    #         "make","made","making","get","got","getting",
    #         "people","person","time","year","years",
    #         "way","thing","things",
    #         "make","think","feel","know","thing","way","want","come","life","new",
    #         "would","could","say","says","said","use","used","using","people","man",
    #         "one","also","get","got","time","series",
    #         'character', 'enjoy', 'end', 'write', 'lot', 'plot', 'star', 'little',
    #         'review', 'recommend', 'definitely', 'interesting', 'need', 'wait', 'start', 'point', 'kind', 'bit',
    #         'believe', 'everything', 'anything', 'nothing',
    #         'ending', 'long', 'though', 'although', 'seem', 'seems', 'reader', 'world',
    #         'amazing', 'wonderful', 'fantastic', 'excellent', 'favorite', 'perfect',
    #         'writing', 'beautiful', 'horrible', 'terrible', 'awful', 'dull', 'boring',
    #         'brilliant', 'superb', 'fascinating', 'incredible', 'unforgettable'
    #     }

    #     nlp = spacy.load('en_core_web_sm', disable=["ner", "parser", "textcat"])
    #     stop_words = nlp.Defaults.stop_words.union(stopwords)

    #     document_text = document['document'].to_list()
    #     document = document.drop('document')

    #     # To heavy 
    #     # nlp_body = list(nlp.pipe(document_text, batch_size = 2000, n_process=-1))
    #     # # document Pos
    #     # document = [
    #     #     [token.lemma_ for token in doc if token.pos_ in {"NOUN", "ADJ"} and token.is_alpha and not token.is_stop] 
    #     #     for doc in nlp_body
    #     # ]

    #     document_tokens = [
    #         [word for word in tokens.split() if word not in stop_words]
    #         for tokens in document_text
    #     ] 

    #     document_cleaned = [" ".join(tokens) for tokens in document_tokens]

    #     document = document.with_columns(
    #         pl.Series('document', document_cleaned)
    #     )
        
    #     return document
    
        