"""
Baseline models for legal document clustering.
Implements LDA, NMF, and TF-IDF + KMeans baseline methods.
"""

import numpy as np
from typing import List, Dict, Any, Tuple
import warnings

from .base_model import BaseClusteringModel


class LDAModel(BaseClusteringModel):
    """Latent Dirichlet Allocation baseline model."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize LDA model.

        Args:
            config: Configuration dictionary with keys:
                - n_topics: Number of topics
                - max_iter: Maximum iterations
                - random_state: Random seed
                - use_gpu: Whether to use GPU (for CuML if available)
        """
        super().__init__(config)
        self.config.setdefault('n_topics', 10)
        self.config.setdefault('max_iter', 100)
        self.config.setdefault('random_state', 42)
        self.config.setdefault('use_gpu', False)

    def fit(self, documents: List[str]) -> 'LDAModel':
        """Train LDA model."""
        # Import based on GPU/CPU
        if self.config['use_gpu']:
            try:
                from cuml.decomposition import LatentDirichletAllocation as cuLDA
                has_cuml = True
            except ImportError:
                from sklearn.decomposition import LatentDirichletAllocation
                has_cuml = False
        else:
            from sklearn.decomposition import LatentDirichletAllocation
            has_cuml = False

        # Prepare data
        from sklearn.feature_extraction.text import CountVectorizer
        self.vectorizer = CountVectorizer(max_features=10000, stop_words='english')
        X = self.vectorizer.fit_transform(documents)

        # Train model
        if has_cuml:
            self.model = cuLDA(
                n_components=self.config['n_topics'],
                max_iter=self.config['max_iter'],
                random_state=self.config['random_state']
            )
        else:
            self.model = LatentDirichletAllocation(
                n_components=self.config['n_topics'],
                max_iter=self.config['max_iter'],
                random_state=self.config['random_state'],
                verbose=0
            )

        self.model.fit(X)
        self.is_fitted = True

        # Store document-topic matrix
        self.doc_topic_matrix = self.model.transform(X)
        return self

    def get_document_embeddings(self, documents: List[str]) -> np.ndarray:
        """Get document-topic distribution as embeddings."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X = self.vectorizer.transform(documents)
        return self.model.transform(X)

    def get_topic_assignments(self, documents: List[str]) -> Tuple[np.ndarray, Dict[int, List[str]]]:
        """Get topic assignments and keywords."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        embeddings = self.get_document_embeddings(documents)
        topic_assignments = np.argmax(embeddings, axis=1)

        # Get top keywords for each topic
        feature_names = self.vectorizer.get_feature_names_out()
        topic_keywords = {}

        for topic_idx, topic in enumerate(self.model.components_):
            top_indices = topic.argsort()[-10:][::-1]
            topic_keywords[topic_idx] = feature_names[top_indices].tolist()

        return topic_assignments, topic_keywords

    def reduce_topics(self, n_topics: int) -> None:
        """Reduce number of topics hierarchically."""
        warnings.warn("LDA does not support topic reduction. Please refit with different n_topics.")


class NMFModel(BaseClusteringModel):
    """Non-negative Matrix Factorization baseline model."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize NMF model.

        Args:
            config: Configuration dictionary with keys:
                - n_topics: Number of topics
                - max_iter: Maximum iterations
                - random_state: Random seed
                - use_gpu: Whether to use GPU (for CuML if available)
        """
        super().__init__(config)
        self.config.setdefault('n_topics', 10)
        self.config.setdefault('max_iter', 1000)
        self.config.setdefault('random_state', 42)
        self.config.setdefault('use_gpu', False)

    def fit(self, documents: List[str]) -> 'NMFModel':
        """Train NMF model."""
        # Import based on GPU/CPU
        if self.config['use_gpu']:
            try:
                from cuml.decomposition import NMF as cuNMF
                has_cuml = True
            except ImportError:
                from sklearn.decomposition import NMF
                has_cuml = False
        else:
            from sklearn.decomposition import NMF
            has_cuml = False

        # Prepare data
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
        X = self.vectorizer.fit_transform(documents)

        # Train model
        if has_cuml:
            self.model = cuNMF(
                n_components=self.config['n_topics'],
                max_iter=self.config['max_iter'],
                random_state=self.config['random_state']
            )
        else:
            self.model = NMF(
                n_components=self.config['n_topics'],
                max_iter=self.config['max_iter'],
                random_state=self.config['random_state'],
                verbose=0
            )

        self.model.fit(X)
        self.is_fitted = True

        # Store document-topic matrix
        self.doc_topic_matrix = self.model.transform(X)
        return self

    def get_document_embeddings(self, documents: List[str]) -> np.ndarray:
        """Get document-topic distribution as embeddings."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X = self.vectorizer.transform(documents)
        return self.model.transform(X)

    def get_topic_assignments(self, documents: List[str]) -> Tuple[np.ndarray, Dict[int, List[str]]]:
        """Get topic assignments and keywords."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        embeddings = self.get_document_embeddings(documents)
        topic_assignments = np.argmax(embeddings, axis=1)

        # Get top keywords for each topic
        feature_names = self.vectorizer.get_feature_names_out()
        topic_keywords = {}

        for topic_idx, topic in enumerate(self.model.components_):
            top_indices = topic.argsort()[-10:][::-1]
            topic_keywords[topic_idx] = feature_names[top_indices].tolist()

        return topic_assignments, topic_keywords

    def reduce_topics(self, n_topics: int) -> None:
        """Reduce number of topics hierarchically."""
        warnings.warn("NMF does not support topic reduction. Please refit with different n_topics.")


class TFIDFKMeansModel(BaseClusteringModel):
    """TF-IDF + KMeans baseline model."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize TF-IDF + KMeans model.

        Args:
            config: Configuration dictionary with keys:
                - n_clusters: Number of clusters
                - max_features: Maximum features for TF-IDF
                - random_state: Random seed
                - use_gpu: Whether to use GPU (for CuML if available)
        """
        super().__init__(config)
        self.config.setdefault('n_clusters', 10)
        self.config.setdefault('max_features', 10000)
        self.config.setdefault('random_state', 42)
        self.config.setdefault('use_gpu', False)

    def fit(self, documents: List[str]) -> 'TFIDFKMeansModel':
        """Train TF-IDF + KMeans model."""
        # Import based on GPU/CPU
        if self.config['use_gpu']:
            try:
                from cuml.cluster import KMeans as cuKMeans
                has_cuml = True
            except ImportError:
                from sklearn.cluster import KMeans
                has_cuml = False
        else:
            from sklearn.cluster import KMeans
            has_cuml = False

        # Prepare TF-IDF features
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.config['max_features'],
            stop_words='english'
        )
        self.X = self.vectorizer.fit_transform(documents)

        # Train KMeans
        if has_cuml:
            self.model = cuKMeans(
                n_clusters=self.config['n_clusters'],
                random_state=self.config['random_state']
            )
        else:
            self.model = KMeans(
                n_clusters=self.config['n_clusters'],
                random_state=self.config['random_state'],
                n_init=10
            )

        self.model.fit(self.X)
        self.is_fitted = True
        return self

    def get_document_embeddings(self, documents: List[str]) -> np.ndarray:
        """Get TF-IDF vectors as embeddings."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        return self.vectorizer.transform(documents).toarray()

    def get_topic_assignments(self, documents: List[str]) -> Tuple[np.ndarray, Dict[int, List[str]]]:
        """Get cluster assignments."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X = self.vectorizer.transform(documents)
        cluster_assignments = self.model.predict(X)

        # No keywords for TF-IDF + KMeans clusters
        keywords = {i: [] for i in range(self.config['n_clusters'])}

        return cluster_assignments, keywords

    def reduce_topics(self, n_topics: int) -> None:
        """Not applicable for KMeans."""
        warnings.warn("KMeans does not support topic reduction. Please refit with different n_clusters.")


# Model registry for easy instantiation
BASELINE_MODELS = {
    'lda': LDAModel,
    'nmf': NMFModel,
    'tfidf_kmeans': TFIDFKMeansModel
}

def get_baseline_model(model_name: str, config: Dict[str, Any]) -> BaseClusteringModel:
    """
    Get a baseline model by name.

    Args:
        model_name: Name of the model ('lda', 'nmf', 'tfidf_kmeans')
        config: Model configuration

    Returns:
        Baseline model instance
    """
    if model_name.lower() not in BASELINE_MODELS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(BASELINE_MODELS.keys())}")

    return BASELINE_MODELS[model_name.lower()](config)
