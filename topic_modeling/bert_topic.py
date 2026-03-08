from bertopic import BERTopic
from umap import UMAP
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.cluster import KMeans
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic.representation import KeyBERTInspired, PartOfSpeech, ZeroShotClassification 
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from bertopic.dimensionality import BaseDimensionalityReduction
from sklearn.decomposition import PCA


## BERTopic Clustering
class BERTopicClustering:
    def __init__(self, cfg):
        self.cfg = cfg
    
    def model(self):
        dim_reduction_model = self.dim_reduction_model()
        clustering_model = self.clustering_model()
        vectorizer_model = self.vectorizer_model()
        ctfidf_model = self.ctfidf_model()
        representation_model = self.representation_model()

        topic_model = BERTopic(
            # embedding_model=SentenceTransformer("all-MiniLM-L6-v2"),
            umap_model=dim_reduction_model,
            hdbscan_model=clustering_model,
            vectorizer_model=vectorizer_model,
            ctfidf_model=ctfidf_model,
            representation_model=representation_model,
            top_n_words=self.cfg.get('top_n_words', 10),
            nr_topics=self.cfg.get('nr_topics', None),
            calculate_probabilities=False,
            verbose=False,
        )
        return topic_model
        

    def dim_reduction_model(self):
        cfg = self.cfg['dim_reduction']
        if cfg['name'] == 'umap':
            cfg_umap = cfg.get('umap_params', {})
            dim_reduction_model = UMAP(
                n_neighbors=cfg_umap.get('n_neighbors', 15),
                n_components=cfg_umap.get('n_components', 5), 
                min_dist=cfg_umap.get('min_dist', 0.0),
                metric=cfg_umap.get('metric', 'cosine'),
                )
        elif cfg['name'] == 'pca':
            cfg_pca = cfg.get('pca_params', {})
            dim_reduction_model = PCA(
                n_components=cfg_pca.get('n_components', 5)
            )
        else:
            dim_reduction_model = BaseDimensionalityReduction()
        return dim_reduction_model

    def clustering_model(self):
        cfg = self.cfg['clustering']
        if cfg['name'] == 'hdbscan':
            cfg = cfg.get('hdbscan_params', {})
            clustering_model = HDBSCAN(
                min_cluster_size=cfg.get('min_cluster_size', 15),
                min_samples=cfg.get('min_samples', None),
                cluster_selection_epsilon=cfg.get('cluster_selection_epsilon', 0.0),
                cluster_selection_method=cfg.get('cluster_selection_method', 'eom'),
                metric=cfg.get('metric', 'euclidean')
            )
        elif cfg['name'] == 'kmeans':
            cfg_kmeans = cfg.get('kmeans_params', {})
            clustering_model = KMeans(
                n_clusters=cfg_kmeans.get('n_clusters', 10),
                random_state=None
            )
        else:
            raise NotImplementedError
        return clustering_model
    
    def vectorizer_model(self):
        cfg = self.cfg['vectorizer']
        if cfg['name'] == 'count':
            cfg = cfg.get('count_params', {})
            if 'ngram_range' in cfg and isinstance(cfg['ngram_range'], list):
                cfg['ngram_range'] = tuple(cfg.get('ngram_range'))
            vectorizer_model = CountVectorizer(
                ngram_range=cfg.get('ngram_range', (1, 2)),
                stop_words=cfg.get('stop_words', 'english'),
                min_df=cfg.get('min_df', 5),
                max_features=cfg.get('max_features', 5000)
            )
        elif cfg['name'] == 'tfidf':
            cfg = cfg.get('tfidf_params', {})
            if 'ngram_range' in cfg and isinstance(cfg['ngram_range'], list):
                cfg['ngram_range'] = tuple(cfg.get('ngram_range'))
            vectorizer_model = TfidfVectorizer(
                ngram_range=cfg.get('ngram_range', (1, 2)),
                stop_words=cfg.get('stop_words', 'english'),
                min_df=cfg.get('min_df', 5),
                max_features=cfg.get('max_features', 5000)
            )
        else:
            raise NotImplementedError
        return vectorizer_model
    
    def ctfidf_model(self):
        cfg = self.cfg['ctfidf']
        if cfg['name'] == 'ctfidf':
            cfg = cfg.get('ctfidf_params', {})
            ctfidf_model = ClassTfidfTransformer(
                reduce_frequent_words=cfg.get('reduce_frequent_words', True),
                bm25_weighting=cfg.get('bm25_weighting', True)
            )
        else:
            raise NotImplementedError
        return ctfidf_model
    
    def representation_model(self):
        cfg = self.cfg['representation']
        if cfg['name'] == 'keybert':
            representation_model = KeyBERTInspired(
                top_n_words=cfg.get('top_n_words', 10),
                nr_repr_docs=cfg.get('nr_repr_docs', 5),
                nr_samples=cfg.get('nr_samples', 500),
                nr_candidate_words=cfg.get('nr_candidate_words', 1000)
            )
        elif cfg['name'] == 'pos':
            cfg = cfg.get('pos_params', {})
            representation_model = PartOfSpeech(
                "en_core_web_md",
                top_n_words=cfg.get('top_n_words', 10),
                pos_patterns=cfg['pos_patterns'],
                )
        elif cfg['name'] == 'zeroshot':
            representation_model = ZeroShotClassification(
                cfg['candidate_topics'], 
                model="facebook/bart-large-mnli")
        
        else:
            representation_model = None
        return representation_model

