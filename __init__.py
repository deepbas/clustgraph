"""
Legal Document Clustering - Modular Implementation

A Python package for reproducing the results from "Hybrid Topic-Semantic Labeling
and Graph Embeddings for Unsupervised Legal Document Clustering".

This package provides:
- Top2Vec implementation for semantic topic modeling
- Node2Vec implementation for graph-based structural learning
- Baseline models (LDA, NMF, TF-IDF + KMeans)
- Hybrid model combining Top2Vec and Node2Vec
- Comprehensive evaluation framework
- Visualization tools
- CPU/GPU toggle functionality
"""

__version__ = "1.0.0"
__author__ = "Deepak Bastola, Woohyeok Choi"
__email__ = "deepak.bastola@example.com"
__description__ = "Modular implementation of Hybrid Topic-Semantic Labeling and Graph Embeddings for Unsupervised Legal Document Clustering"

# Import main classes for easy access
from .config import get_config, print_config
from .data_loader import LegalDataLoader
from .models import (
    Top2VecModel,
    Node2VecModel,
    LDAModel,
    NMFModel,
    TFIDFKMeansModel
)
from .evaluation.metrics import ClusteringEvaluator, BaselineComparator
from .visualization.plots import ClusterVisualizer
from .utils.device_utils import set_compute_mode, check_gpu_compatibility

__all__ = [
    # Version info
    '__version__',
    '__author__',
    '__email__',
    '__description__',

    # Config
    'get_config',
    'print_config',

    # Data loading
    'LegalDataLoader',

    # Models
    'Top2VecModel',
    'Node2VecModel',
    'LDAModel',
    'NMFModel',
    'TFIDFKMeansModel',

    # Evaluation
    'ClusteringEvaluator',
    'BaselineComparator',

    # Visualization
    'ClusterVisualizer',

    # Device utilities
    'set_compute_mode',
    'check_gpu_compatibility',
]


def setup_logging(level: str = "INFO") -> None:
    """
    Setup logging for the package.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    import logging

    # Create logger
    logger = logging.getLogger("legal_doc_clustering")
    logger.setLevel(getattr(logging, level.upper()))

    # Create console handler
    handler = logging.StreamHandler()
    handler.setLevel(getattr(logging, level.upper()))

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    handler.setFormatter(formatter)

    # Add handler to logger
    if not logger.handlers:
        logger.addHandler(handler)

    return logger


# Initialize logging when package is imported
logger = setup_logging("INFO")
logger.info("Legal Document Clustering package initialized")


























































































































































































































































































































