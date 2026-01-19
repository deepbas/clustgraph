"""
Evaluation metrics for legal document clustering.
Includes internal and external validation metrics.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score
)


class ClusteringEvaluator:
    """Evaluator for clustering models."""

    def __init__(self, use_gpu: bool = False):
        """
        Initialize evaluator.

        Args:
            use_gpu: Whether to use GPU-accelerated metrics (CuML) if available
        """
        self.use_gpu = use_gpu
        self._setup_gpu_metrics()

    def _setup_gpu_metrics(self) -> None:
        """Setup GPU-accelerated metrics if available."""
        if self.use_gpu:
            try:
                from cuml.metrics import (
                    silhouette_score as cu_silhouette,
                    davies_bouldin_score as cu_davies_bouldin
                )
                self.gpu_silhouette = cu_silhouette
                self.gpu_davies_bouldin = cu_davies_bouldin
                self.has_cuml = True
            except ImportError:
                self.has_cuml = False
        else:
            self.has_cuml = False

    def compute_internal_metrics(self, embeddings: np.ndarray,
                                 cluster_labels: np.ndarray) -> Dict[str, float]:
        """
        Compute internal clustering validation metrics.

        Args:
            embeddings: Document embeddings
            cluster_labels: Cluster assignments

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        # Silhouette Score (higher is better, range [-1, 1])
        try:
            if self.has_cuml:
                score = self.gpu_silhouette(embeddings, cluster_labels)
            else:
                score = silhouette_score(embeddings, cluster_labels, metric='cosine')
            metrics['silhouette'] = float(score)
        except Exception as e:
            metrics['silhouette'] = np.nan

        # Davies-Bouldin Score (lower is better)
        try:
            if self.has_cuml:
                score = self.gpu_davies_bouldin(embeddings, cluster_labels)
            else:
                score = davies_bouldin_score(embeddings, cluster_labels)
            metrics['davies_bouldin'] = float(score)
        except Exception as e:
            metrics['davies_bouldin'] = np.nan

        # Calinski-Harabasz Score (higher is better)
        try:
            score = calinski_harabasz_score(embeddings, cluster_labels)
            metrics['calinski_harabasz'] = float(score)
        except Exception as e:
            metrics['calinski_harabasz'] = np.nan

        return metrics

    def compute_external_metrics(self, true_labels: np.ndarray,
                                 cluster_labels: np.ndarray) -> Dict[str, float]:
        """
        Compute external clustering validation metrics.

        Args:
            true_labels: Ground truth labels
            cluster_labels: Predicted cluster assignments

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        # Adjusted Rand Index (higher is better, range [-1, 1])
        try:
            score = adjusted_rand_score(true_labels, cluster_labels)
            metrics['adjusted_rand'] = float(score)
        except Exception as e:
            metrics['adjusted_rand'] = np.nan

        # Normalized Mutual Information (higher is better, range [0, 1])
        try:
            score = normalized_mutual_info_score(true_labels, cluster_labels)
            metrics['normalized_mutual_info'] = float(score)
        except Exception as e:
            metrics['normalized_mutual_info'] = np.nan

        # V-Measure (higher is better, range [0, 1])
        try:
            score = v_measure_score(true_labels, cluster_labels)
            metrics['v_measure'] = float(score)
        except Exception as e:
            metrics['v_measure'] = np.nan

        return metrics

    def compute_topic_coherence(self, topic_keywords: Dict[int, List[str]],
                                documents: List[str]) -> Dict[str, float]:
        """
        Compute topic coherence metrics.

        Args:
            topic_keywords: Dictionary mapping topic ID to list of keywords
            documents: List of document texts

        Returns:
            Dictionary of coherence metrics
        """
        try:
            from gensim.models.coherencemodel import CoherenceModel
            from gensim.corpora.dictionary import Dictionary
        except ImportError:
            raise ImportError("Please install gensim: pip install gensim")

        # Prepare data
        texts = [doc.lower().split() for doc in documents]
        dictionary = Dictionary(texts)

        # Convert topic keywords to word IDs
        topics = []
        for topic_id, keywords in topic_keywords.items():
            word_ids = [dictionary.token2id.get(word.lower(), -1)
                       for word in keywords if word.lower() in dictionary.token2id]
            topics.append([wid for wid in word_ids if wid != -1])

        # Compute coherence
        coherence_model = CoherenceModel(
            topics=topics,
            texts=texts,
            dictionary=dictionary,
            coherence='c_v'
        )

        coherence_scores = coherence_model.get_coherence_per_topic()

        return {
            'avg_coherence': np.mean(coherence_scores),
            'min_coherence': np.min(coherence_scores),
            'max_coherence': np.max(coherence_scores)
        }

    def evaluate_all(self, embeddings: np.ndarray,
                     cluster_labels: np.ndarray,
                     true_labels: Optional[np.ndarray] = None,
                     topic_keywords: Optional[Dict[int, List[str]]] = None,
                     documents: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Compute all evaluation metrics.

        Args:
            embeddings: Document embeddings
            cluster_labels: Cluster assignments
            true_labels: Optional ground truth labels
            topic_keywords: Optional topic keywords
            documents: Optional raw documents for coherence

        Returns:
            Dictionary containing all metrics
        """
        results = {}

        # Internal metrics
        results['internal'] = self.compute_internal_metrics(embeddings, cluster_labels)

        # External metrics (if true labels provided)
        if true_labels is not None:
            results['external'] = self.compute_external_metrics(true_labels, cluster_labels)

        # Coherence (if keywords and documents provided)
        if topic_keywords is not None and documents is not None:
            try:
                results['coherence'] = self.compute_topic_coherence(topic_keywords, documents)
            except Exception as e:
                print(f"Warning: Could not compute coherence: {e}")
                results['coherence'] = {'avg_coherence': np.nan,
                                       'min_coherence': np.nan,
                                       'max_coherence': np.nan}

        # Basic statistics
        n_clusters = len(set(cluster_labels))
        cluster_sizes = np.bincount(cluster_labels)

        results['statistics'] = {
            'n_clusters': int(n_clusters),
            'mean_cluster_size': float(np.mean(cluster_sizes)),
            'std_cluster_size': float(np.std(cluster_sizes)),
            'min_cluster_size': int(np.min(cluster_sizes)),
            'max_cluster_size': int(np.max(cluster_sizes))
        }

        return results


class BaselineComparator:
    """Compare multiple baseline models."""

    def __init__(self, evaluator: Optional[ClusteringEvaluator] = None):
        """
        Initialize comparator.

        Args:
            evaluator: Optional evaluator instance
        """
        self.evaluator = evaluator or ClusteringEvaluator()
        self.results = {}

    def compare_models(self, models: Dict[str, Any],
                      documents: List[str],
                      embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
                      true_labels: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Compare multiple models.

        Args:
            models: Dictionary mapping model names to model instances
            documents: List of document texts
            embeddings_dict: Optional dictionary of precomputed embeddings
            true_labels: Optional ground truth labels

        Returns:
            DataFrame comparing model performance
        """
        comparison_results = []

        for model_name, model in models.items():
            print(f"Evaluating {model_name}...")

            # Get embeddings
            if embeddings_dict and model_name in embeddings_dict:
                embeddings = embeddings_dict[model_name]
            else:
                embeddings = model.get_document_embeddings(documents)

            # Get cluster assignments
            cluster_labels, topic_keywords = model.get_topic_assignments(documents)

            # Evaluate
            results = self.evaluator.evaluate_all(
                embeddings=embeddings,
                cluster_labels=cluster_labels,
                true_labels=true_labels,
                topic_keywords=topic_keywords if hasattr(model, 'reduce_topics') else None,
                documents=documents
            )

            # Flatten results for DataFrame
            flat_results = {'model': model_name}

            # Add internal metrics
            for metric, value in results['internal'].items():
                flat_results[f'internal_{metric}'] = value

            # Add external metrics if available
            if 'external' in results:
                for metric, value in results['external'].items():
                    flat_results[f'external_{metric}'] = value

            # Add statistics
            for metric, value in results['statistics'].items():
                flat_results[f'stats_{metric}'] = value

            comparison_results.append(flat_results)

        return pd.DataFrame(comparison_results)

    def get_best_model(self, comparison_df: pd.DataFrame,
                      metric: str = 'internal_silhouette',
                      maximize: bool = True) -> str:
        """
        Get the best model based on a specific metric.

        Args:
            comparison_df: DataFrame from compare_models
            metric: Metric name to use for comparison
            maximize: Whether higher values are better

        Returns:
            Name of the best model
        """
        if maximize:
            best_idx = comparison_df[metric].idxmax()
        else:
            best_idx = comparison_df[metric].idxmin()

        return comparison_df.loc[best_idx, 'model']


def format_results(results: Dict[str, Any],
                  precision: int = 4) -> Dict[str, Any]:
    """
    Format results with proper precision.

    Args:
        results: Results dictionary
        precision: Decimal precision

    Returns:
        Formatted results dictionary
    """
    formatted = {}

    for category, metrics in results.items():
        formatted[category] = {}
        for metric, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                if np.isnan(value):
                    formatted[category][metric] = 'N/A'
                else:
                    formatted[category][metric] = round(float(value), precision)
            else:
                formatted[category][metric] = value

    return formatted


def print_results(results: Dict[str, Any]) -> None:
    """Print formatted results."""
    formatted = format_results(results)

    for category, metrics in formatted.items():
        print(f"\n{category.upper()} METRICS:")
        print("-" * 30)
        for metric, value in metrics.items():
            print(f"{metric}: {value}")
