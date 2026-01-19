"""
Main driver script for legal document clustering experiments.
Reproduces the basic results from the paper comparing various models.
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Any, List

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config, print_config
from data_loader import LegalDataLoader, load_all_datasets
from models import (
    Top2VecModel,
    Node2VecModel,
    LDAModel,
    NMFModel,
    TFIDFKMeansModel
)
from evaluation.metrics import ClusteringEvaluator, BaselineComparator, print_results
from visualization.plots import ClusterVisualizer
from utils.device_utils import set_compute_mode, check_gpu_compatibility


def run_baseline_comparison(config: Dict[str, Any], documents: List[str],
                          true_labels: List[str] = None) -> Dict[str, Any]:
    """
    Run baseline model comparison.

    Args:
        config: Experiment configuration
        documents: List of document texts
        true_labels: Optional ground truth labels

    Returns:
        Dictionary with comparison results
    """
    print("\n" + "="*60)
    print("BASELINE MODEL COMPARISON")
    print("="*60)

    models = {}

    # Top2Vec
    if config['models']['top2vec']['enabled']:
        print("\n📊 Training Top2Vec model...")
        start_time = time.time()

        top2vec = Top2VecModel(config['models']['top2vec'])
        top2vec.fit(documents)

        print(f"✓ Top2Vec training completed in {time.time() - start_time:.2f} seconds")
        print(f"  Identified {top2vec.get_num_topics()} topics")
        models['Top2Vec'] = top2vec

    # Node2Vec
    if config['models']['node2vec']['enabled'] and 'Top2Vec' in models:
        print("\n📊 Training Node2Vec model...")
        start_time = time.time()

        # Get topic assignments from Top2Vec to build graph
        topic_assignments, topic_keywords = top2vec.get_topic_assignments(documents)
        n_topics = top2vec.get_num_topics()

        # Build document-topic edges
        document_topic_edges = [(i, int(topic_assignments[i]))
                               for i in range(len(documents))]

        node2vec = Node2VecModel(config['models']['node2vec'])
        node2vec.build_graph(document_topic_edges, len(documents), n_topics)
        node2vec.fit()

        print(f"✓ Node2Vec training completed in {time.time() - start_time:.2f} seconds")
        models['Node2Vec'] = node2vec

    # LDA
    if config['models']['lda']['enabled']:
        print("\n📊 Training LDA model...")
        start_time = time.time()

        lda = LDAModel(config['models']['lda'])
        lda.fit(documents)

        print(f"✓ LDA training completed in {time.time() - start_time:.2f} seconds")
        models['LDA'] = lda

    # NMF
    if config['models']['nmf']['enabled']:
        print("\n📊 Training NMF model...")
        start_time = time.time()

        nmf = NMFModel(config['models']['nmf'])
        nmf.fit(documents)

        print(f"✓ NMF training completed in {time.time() - start_time:.2f} seconds")
        models['NMF'] = nmf

    # TF-IDF + KMeans
    if config['models']['tfidf_kmeans']['enabled']:
        print("\n📊 Training TF-IDF + KMeans model...")
        start_time = time.time()

        tfidf_kmeans = TFIDFKMeansModel(config['models']['tfidf_kmeans'])
        tfidf_kmeans.fit(documents)

        print(f"✓ TF-IDF + KMeans training completed in {time.time() - start_time:.2f} seconds")
        models['TF-IDF+KMeans'] = tfidf_kmeans

    # Evaluate and compare models
    if config['evaluation']['enabled']:
        print("\n📈 Evaluating models...")
        comparator = BaselineComparator()

        true_labels_array = None
        if true_labels is not None:
            # Convert labels to numeric
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            true_labels_array = label_encoder.fit_transform(true_labels)

        comparison_df = comparator.compare_models(
            models=models,
            documents=documents,
            true_labels=true_labels_array
        )

        print("\n" + "="*60)
        print("COMPARISON RESULTS")
        print("="*60)
        print(comparison_df.to_string(index=False))

        # Get best model
        best_model = comparator.get_best_model(comparison_df, metric='internal_silhouette')
        print(f"\n🏆 Best Model (by Silhouette Score): {best_model}")

        return {
            'models': models,
            'comparison_df': comparison_df,
            'best_model': best_model
        }

    return {'models': models}


def run_hybrid_model(config: Dict[str, Any], documents: List[str],
                    top2vec: Top2VecModel, node2vec: Node2VecModel) -> Dict[str, Any]:
    """
    Run hybrid Top2Vec + Node2Vec model.

    Args:
        config: Experiment configuration
        documents: List of document texts
        top2vec: Trained Top2Vec model
        node2vec: Trained Node2Vec model

    Returns:
        Dictionary with hybrid model results
    """
    print("\n" + "="*60)
    print("HYBRID MODEL (Top2Vec + Node2Vec)")
    print("="*60)

    if not config['hybrid']['enabled']:
        print("Hybrid model is disabled in configuration.")
        return {}

    print("\n🔧 Building hybrid embeddings...")
    start_time = time.time()

    # Get embeddings from both models
    top2vec_embeddings = top2vec.get_document_embeddings(documents)
    node2vec_embeddings = node2vec.get_document_embeddings()

    # Get topic assignments from Top2Vec
    topic_assignments, topic_keywords = top2vec.get_topic_assignments(documents)

    # Create hybrid embeddings
    if config['hybrid']['concatenate_embeddings']:
        # Concatenate embeddings
        weight = config['hybrid']['weight_node2vec']
        hybrid_embeddings = np.concatenate([
            top2vec_embeddings * (1 - weight),
            node2vec_embeddings * weight
        ], axis=1)
    else:
        # Average embeddings
        hybrid_embeddings = (top2vec_embeddings + node2vec_embeddings) / 2

    print(f"✓ Hybrid embeddings created in {time.time() - start_time:.2f} seconds")
    print(f"  Shape: {hybrid_embeddings.shape}")

    # Cluster hybrid embeddings
    print("\n📊 Clustering hybrid embeddings...")
    start_time = time.time()

    from sklearn.cluster import KMeans
    n_clusters = len(set(topic_assignments))

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    hybrid_clusters = kmeans.fit_predict(hybrid_embeddings)

    print(f"✓ Clustering completed in {time.time() - start_time:.2f} seconds")

    # Get topic labels from Top2Vec
    topic_labels = top2vec.get_topic_labels()

    return {
        'embeddings': hybrid_embeddings,
        'cluster_labels': hybrid_clusters,
        'topic_labels': topic_labels,
        'topic_keywords': topic_keywords
    }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Legal Document Clustering Experiments')
    parser.add_argument('--dataset', type=str, default='acord',
                       choices=['acord', 'cuad'],
                       help='Dataset to use')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU acceleration')
    parser.add_argument('--fraction', type=float, default=1.0,
                       help='Fraction of data to use (0.0 to 1.0)')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to custom config file')
    parser.add_argument('--output', type=str, default='./output',
                       help='Output directory')
    parser.add_argument('--figures', type=str, default='./figures',
                       help='Figures directory')
    parser.add_argument('--skip-visualization', action='store_true',
                       help='Skip generating visualizations')

    args = parser.parse_args()

    # Check GPU compatibility
    if args.gpu:
        compatible, message = check_gpu_compatibility()
        print(f"GPU Check: {message}")
        if not compatible:
            print("Falling back to CPU mode.")
            args.gpu = False

    # Get configuration
    config = get_config(
        dataset=args.dataset,
        use_gpu=args.gpu,
        data_fraction=args.fraction
    )

    # Update directories if specified
    config['output_dir'] = args.output
    config['figures_dir'] = args.figures

    # Print configuration
    print_config(config)

    # Load data
    print(f"\n📂 Loading {args.dataset.upper()} dataset...")
    loader = LegalDataLoader(data_dir=config['data_dir'])

    if args.dataset == 'acord':
        data = loader.load_acord(
            data_fraction=config['data_fraction'],
            create_classification=True
        )
        documents = data['corpus']['text'].tolist()
        # Use train classification labels if available
        true_labels = None
        if 'train_classification' in data:
            true_labels = data['train_classification']['label'].tolist()
    else:  # cuad
        data = loader.load_cuad(data_fraction=config['data_fraction'])
        documents = data['train']['context'].tolist()
        true_labels = None

    print(f"✓ Loaded {len(documents)} documents")

    # Run baseline comparison
    results = run_baseline_comparison(config, documents, true_labels)

    # Run hybrid model if both Top2Vec and Node2Vec are available
    if ('Top2Vec' in results.get('models', {}) and
        'Node2Vec' in results.get('models', {}) and
        config['hybrid']['enabled']):

        hybrid_results = run_hybrid_model(
            config,
            documents,
            results['models']['Top2Vec'],
            results['models']['Node2Vec']
        )

        # Evaluate hybrid model
        if config['evaluation']['enabled']:
            print("\n📈 Evaluating hybrid model...")

            evaluator = ClusteringEvaluator(use_gpu=config['use_gpu'])
            hybrid_eval = evaluator.evaluate_all(
                embeddings=hybrid_results['embeddings'],
                cluster_labels=hybrid_results['cluster_labels'],
                true_labels=np.array(true_labels) if true_labels else None,
                topic_keywords=hybrid_results['topic_keywords'],
                documents=documents
            )

            print("\n" + "="*60)
            print("HYBRID MODEL EVALUATION")
            print("="*60)
            print_results(hybrid_eval)

    # Generate visualizations
    if config['visualization']['enabled'] and not args.skip_visualization:
        print("\n📊 Generating visualizations...")
        visualizer = ClusterVisualizer(fig_dir=config['figures_dir'])

        if 'hybrid_results' in locals():
            # Visualize hybrid model
            visualizer.save_all_visualizations(
                'hybrid_model',
                hybrid_results,
                hybrid_results['embeddings'],
                hybrid_results['cluster_labels'],
                hybrid_results['topic_labels']
            )

        print("✓ Visualizations saved to", config['figures_dir'])

    print("\n" + "="*60)
    print("✅ ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()


























































































































































































































































































































































































