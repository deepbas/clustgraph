"""
Optimal configuration file for legal document clustering experiments.
Uses state-of-the-art models and parameters for maximum performance.
"""

import os
from typing import Dict, Any, List

# Default paths
DEFAULT_DATA_PATH = "./data"
DEFAULT_OUTPUT_PATH = "./results"
DEFAULT_FIGURES_PATH = "./figures"

# Model configurations
TOP2VEC_CONFIG = {
    "embedding_model": "all-MiniLM-L6-v2",  
    "speed": "deep-learn",  
    "workers": 8,  # More workers
    "umap_args": {
        "n_neighbors": 10,  # Optimized
        "n_components": 5,  # Optimized
        "min_dist": 0.05,  # Closer clusters
        "metric": "cosine",
        "random_state": 42,
        "verbose": False
    },
    "hdbscan_args": {
        "min_cluster_size": 25,  # Optimized
        "min_samples": 15,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "prediction_data": True
    },
    "hdbscan_args_small": {  # For small datasets < 50 docs
        "min_cluster_size": 8,
        "min_samples": 3,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "prediction_data": True
    },
    "min_count": 3,  # Minimum word frequency
    "random_state": 42,
}

NODE2VEC_CONFIG = {
    "dimensions": 128,  # Optimized
    "walk_length": 20,  # Optimized
    "num_walks": 10,  # Optimized
    "workers": 8,
    "window": 10,  # Context window size
    "min_count": 1,  # Keep all words
    "sg": 1,  # Skip-gram model
    "iter": 10,  # Training iterations
    "hs": 0,  # Negative sampling
    "negative": 10,
    "random_state": 42,
}

# Dataset-specific configurations
DATASET_CONFIGS = {
    "acord": {
        "min_docs": 50,
        "max_docs": None,  # No limit
        "test_size": 0.2,  # 80/20 train/test split
        "top2vec": TOP2VEC_CONFIG,
        "node2vec": NODE2VEC_CONFIG,
        "preprocessing": {
            "min_word_length": 3,
            "max_word_length": 50,
            "remove_numbers": True,
            "remove_punctuation": True,
            "lowercase": True,
            "remove_stopwords": True,
        }
    },
    "cuad": {
        "min_docs": 100,  # Larger dataset, higher threshold
        "max_docs": None,
        "test_size": 0.2,
        "top2vec": TOP2VEC_CONFIG,
        "node2vec": NODE2VEC_CONFIG,
        "preprocessing": {
            "min_word_length": 3,
            "max_word_length": 50,
            "remove_numbers": True,
            "remove_punctuation": True,
            "lowercase": True,
            "remove_stopwords": True,
        }
    }
}

# Baseline model configurations
BASELINE_CONFIGS = {
    "lda": {
        "n_topics": 15,  # More topics for better granularity
        "max_iter": 500,  # More iterations for convergence
        "learning_method": "batch",
        "evaluate_every": 10,
        "n_jobs": -1,
        "random_state": 42,
    },
    "nmf": {
        "n_topics": 15,
        "max_iter": 2000,  # More iterations
        "init": "nndsvda",  # Better initialization
        "solver": "cd",  # Coordinate descent
        "random_state": 42,
    },
    "tfidf_kmeans": {
        "n_clusters": 15,  # Matching number of topics
        "max_iter": 1000,  # More iterations
        "n_init": 50,  # More initializations
        "random_state": 42,
        "max_features": 20000,  # More features
    }
}

# Model enable/disable flags and configurations for main.py
MODEL_CONFIGS = {
    "top2vec": {
        "enabled": True,
        **TOP2VEC_CONFIG
    },
    "node2vec": {
        "enabled": True,
        **NODE2VEC_CONFIG
    },
    "lda": {
        "enabled": True,
        **BASELINE_CONFIGS["lda"]
    },
    "nmf": {
        "enabled": True,
        **BASELINE_CONFIGS["nmf"]
    },
    "tfidf_kmeans": {
        "enabled": True,
        **BASELINE_CONFIGS["tfidf_kmeans"]
    }
}

# Evaluation configuration
EVALUATION_CONFIG = {
    "enabled": True,
    "metrics": [
        "silhouette_score",
        "davies_bouldin_score",
        "calinski_harabasz_score",
        "coherence_score"
    ],
    "coherence_model": {
        "window": 10,  # Context window for coherence
        "topn": 25,  # Top N words to consider
        "measure": "c_npmi",  # Normalized pointwise mutual information
    }
}

# Hybrid model configuration
HYBRID_CONFIG = {
    "enabled": True,
    "top2vec_weight": 0.6,  # Weight for Top2Vec embeddings
    "node2vec_weight": 0.4,  # Weight for Node2Vec embeddings
    "final_clustering": "hdbscan",  # hdbscan, kmeans, or agglomerative
    "hdbscan_args": {
        "min_cluster_size": 20,
        "min_samples": 10,
        "metric": "euclidean",
        "cluster_selection_method": "eom"
    },
    "kmeans_args": {
        "n_clusters": 15,
        "init": "k-means++",
        "n_init": 50,
        "max_iter": 1000,
        "random_state": 42,
    },
    "agglomerative_args": {
        "n_clusters": 15,
        "metric": "cosine",
        "linkage": "average",
    }
}

# Experiment configuration
EXPERIMENT_CONFIG = {
    "n_runs": 5,  # Number of runs for statistical significance
    "cross_validation_folds": 5,  # For robust evaluation
    "test_size": 0.2,
    "stratify": True,  # Stratified sampling
}


def get_config(dataset: str = "acord", use_gpu: bool = False, data_fraction: float = 1.0,
               data_path: str = None, output_path: str = None, figures_path: str = None) -> Dict[str, Any]:
    """Get optimal configuration for the experiment."""
    if data_path is None:
        data_path = DEFAULT_DATA_PATH
    if output_path is None:
        output_path = DEFAULT_OUTPUT_PATH
    if figures_path is None:
        figures_path = DEFAULT_FIGURES_PATH

    # Create directories
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(figures_path, exist_ok=True)

    # Ensure dataset config exists
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset}")

    config = {
        "dataset": dataset,
        "use_gpu": use_gpu,
        "data_fraction": data_fraction,
        "data_dir": data_path,
        "output_path": output_path,
        "figures_path": figures_path,
        "models": MODEL_CONFIGS,
        "dataset_config": DATASET_CONFIGS[dataset],
        "baseline_configs": BASELINE_CONFIGS,
        "evaluation": EVALUATION_CONFIG,
        "hybrid": HYBRID_CONFIG,
        "experiment": EXPERIMENT_CONFIG,
    }

    return config


def print_config(config: Dict[str, Any]) -> None:
    """Print configuration in a readable format."""
    print(f"Dataset: {config['dataset']}")
    print(f"GPU: {config['use_gpu']}")
    print(f"Data fraction: {config['data_fraction']}")
    print(f"Data path: {config['data_dir']}")
    print(f"Output path: {config['output_path']}")
    print(f"Figures path: {config['figures_path']}")
    print(f"\nExperiment config:")
    print(f"  Runs: {config['experiment']['n_runs']}")
    print(f"  Cross-validation folds: {config['experiment']['cross_validation_folds']}")
    print("\nModel configurations:")
    for model, params in config["dataset_config"].items():
        if isinstance(params, dict) and model != "node2vec":
            print(f"  {model}: {params}")
