"""
Optimized main driver script for legal document clustering experiments.
Uses state-of-the-art models and configurations for maximum performance.
"""

import os
import sys
import argparse
import time
import json
import psutil
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config, print_config
from data_loader_optimal import LegalDataLoaderOptimal
from models import (
    Top2VecModel,
    Node2VecModel,
    LDAModel,
    NMFModel,
    TFIDFKMeansModel
)
from evaluation.metrics import compute_all_metrics
from visualization.visualizer import VisualizationEngine
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExperimentMonitor:
    """Monitor experiment progress and resource usage."""

    def __init__(self):
        self.start_time = time.time()
        self.steps = []

    def log_step(self, name: str, **kwargs):
        """Log a step with timing and resources."""
        elapsed = time.time() - self.start_time
        memory = psutil.virtual_memory()

        step_info = {
            'name': name,
            'elapsed_time': elapsed,
            'memory_percent': memory.percent,
            'memory_gb': memory.used / (1024**3),
            **kwargs
        }

        self.steps.append(step_info)

        logger.info(f"📊 Step: {name} | Time: {elapsed:.2f}s | RAM: {memory.percent:.1f}%")

    def get_summary(self) -> Dict[str, Any]:
        """Get experiment summary."""
        total_time = time.time() - self.start_time
        return {
            'total_time_seconds': total_time,
            'total_time_formatted': self._format_time(total_time),
            'steps': self.steps
        }

    def _format_time(self, seconds: float) -> str:
        """Format time in human-readable format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class OptimalExperimentRunner:
    """Optimized experiment runner with state-of-the-art models."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.monitor = ExperimentMonitor()
        self.results = {}

        # Create output directories
        Path(config['output_path']).mkdir(parents=True, exist_ok=True)
        Path(config['figures_path']).mkdir(parents=True, exist_ok=True)

    def run_complete_experiment(self):
        """Run complete optimized experiment."""
        logger.info("🚀 Starting optimal legal document clustering experiment")

        # 1. Load and preprocess data
        self.monitor.log_step("Starting data loading")
        documents, metadata, true_labels = self.load_and_preprocess_data()
        self.monitor.log_step("Data loading completed", n_documents=len(documents))

        # Analyze dataset
        self.analyze_dataset(documents, metadata)

        # 2. Run baseline comparison
        self.monitor.log_step("Starting baseline comparison")
        baseline_results = self.run_baseline_comparison(documents, true_labels)
        self.results['baseline'] = baseline_results
        self.monitor.log_step("Baseline comparison completed", n_models=len(baseline_results))

        # 3. Run hybrid experiments
        if self.config['hybrid']['enabled']:
            self.monitor.log_step("Starting hybrid experiments")
            hybrid_results = self.run_hybrid_experiments(documents, true_labels)
            self.results['hybrid'] = hybrid_results
            self.monitor.log_step("Hybrid experiments completed")

        # 4. Generate visualizations
        if not self.config.get('skip_visualization', False):
            self.monitor.log_step("Starting visualization generation")
            self.generate_visualizations(documents, baseline_results)
            self.monitor.log_step("Visualization generation completed")

        # 5. Save results
        self.monitor.log_step("Saving results")
        self.save_results()
        self.monitor.log_step("Results saved")

        # Print experiment summary
        summary = self.monitor.get_summary()
        logger.info(f"\n✅ Experiment completed in {summary['total_time_formatted']}")
        logger.info(f"📊 Baseline models tested: {len(baseline_results)}")

        return self.results

    def load_and_preprocess_data(self) -> Tuple[List[str], pd.DataFrame, List[int]]:
        """Load and preprocess data with optimal settings."""
        dataset_name = self.config['dataset']

        # Initialize enhanced data loader
        data_loader = LegalDataLoaderOptimal(self.config['dataset_config'])

        # Load dataset
        if dataset_name == "acord":
            documents, metadata = data_loader.load_acord(self.config['data_fraction'])
        elif dataset_name == "cuad":
            documents, metadata = data_loader.load_cuad(self.config['data_fraction'])
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        # Validate documents
        documents, removed_indices = data_loader.validate_documents(documents, min_length=50)

        if removed_indices:
            logger.warning(f"Removed {len(removed_indices)} short documents")
            metadata = metadata.drop(removed_indices).reset_index(drop=True)

        # Generate synthetic labels for evaluation (if not present)
        true_labels = self._generate_synthetic_labels(documents, metadata)

        return documents, metadata, true_labels

    def _generate_synthetic_labels(self, documents: List[str], metadata: pd.DataFrame) -> List[int]:
        """Generate synthetic labels for evaluation."""
        if 'contract_type' in metadata.columns:
            # Use contract types as labels if available
            contract_types = metadata['contract_type'].astype('category')
            return contract_types.cat.codes.tolist()
        else:
            # Generate dummy labels based on document length
            lengths = [len(doc) for doc in documents]
            # Simple quantization into 5 bins
            return pd.qcut(lengths, q=min(5, len(lengths)), labels=False).tolist()

    def analyze_dataset(self, documents: List[str], metadata: pd.DataFrame):
        """Analyze dataset characteristics."""
        data_loader = LegalDataLoaderOptimal(self.config['dataset_config'])
        stats = data_loader.analyze_dataset(documents, metadata)

        # Save analysis
        analysis_file = Path(self.config['output_path']) / "dataset_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(stats, f, indent=2)

    def run_baseline_comparison(self, documents: List[str], true_labels: List[int]) -> Dict[str, Any]:
        """Run optimized baseline model comparison."""
        results = {}
        models = {
            'top2vec': Top2VecModel,
            'node2vec': Node2VecModel,
            'lda': LDAModel,
            'nmf': NMFModel,
            'tfidf_kmeans': TFIDFKMeansModel
        }

        for model_name, model_class in models.items():
            if not self.config['models'][model_name]['enabled']:
                logger.info(f"Skipping {model_name} (disabled in config)")
                continue

            try:
                logger.info(f"\n📊 Training {model_name.upper()} model...")
                start_time = time.time()

                # Initialize model with optimized config
                model = model_class(self.config['models'][model_name])

                # Train model
                model.fit(documents)
                train_time = time.time() - start_time

                # Get predictions
                topic_assignments, topic_keywords = model.get_topic_assignments(documents)

                # Compute metrics
                metrics = compute_all_metrics(
                    documents=documents,
                    true_labels=true_labels,
                    pred_labels=topic_assignments,
                    topic_keywords=topic_keywords,
                    embeddings=model.get_document_embeddings(documents),
                    evaluation_config=self.config['evaluation']
                )

                # Store results
                results[model_name] = {
                    'metrics': metrics,
                    'topic_assignments': topic_assignments,
                    'topic_keywords': topic_keywords,
                    'n_topics': len(topic_keywords),
                    'train_time': train_time,
                    'train_time_formatted': self.monitor._format_time(train_time)
                }

                logger.info(f"✓ {model_name.upper()} completed in {train_time:.2f}s")
                logger.info(f"  Topics identified: {len(topic_keywords)}")
                logger.info(f"  Silhouette score: {metrics.get('internal_silhouette', 'N/A'):.4f}")

            except Exception as e:
                logger.error(f"❌ Error with {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}

        return results

    def run_hybrid_experiments(self, documents: List[str], true_labels: List[int]) -> Dict[str, Any]:
        """Run optimized hybrid model experiments."""
        results = {}

        try:
            logger.info("\n🔬 Running hybrid experiments...")

            # Get embeddings from Top2Vec and Node2Vec
            top2vec_model = Top2VecModel(self.config['models']['top2vec'])
            top2vec_model.fit(documents)
            top2vec_embeddings = top2vec_model.get_document_embeddings(documents)

            node2vec_model = Node2VecModel(self.config['models']['node2vec'])
            node2vec_model.fit(documents)
            node2vec_embeddings = node2vec_model.get_document_embeddings(documents)

            # Combine embeddings with optimal weights
            weights = self.config['hybrid']
            combined_embeddings = (
                weights['top2vec_weight'] * top2vec_embeddings +
                weights['node2vec_weight'] * node2vec_embeddings
            )

            # Apply final clustering
            clustering_method = weights['final_clustering']
            cluster_assignments = self._apply_clustering(combined_embeddings, clustering_method)

            # Get topic keywords for hybrid clusters
            topic_keywords = self._extract_hybrid_keywords(documents, cluster_assignments)

            # Compute metrics
            metrics = compute_all_metrics(
                documents=documents,
                true_labels=true_labels,
                pred_labels=cluster_assignments,
                topic_keywords=topic_keywords,
                embeddings=combined_embeddings,
                evaluation_config=self.config['evaluation']
            )

            results['top2vec_node2vec_hybrid'] = {
                'metrics': metrics,
                'topic_assignments': cluster_assignments,
                'topic_keywords': topic_keywords,
                'n_topics': len(topic_keywords),
                'weights': weights,
                'clustering_method': clustering_method
            }

            logger.info(f"✓ Hybrid model completed")
            logger.info(f"  Topics identified: {len(topic_keywords)}")
            logger.info(f"  Silhouette score: {metrics.get('internal_silhouette', 'N/A'):.4f}")

        except Exception as e:
            logger.error(f"❌ Error in hybrid experiments: {str(e)}")
            results['error'] = str(e)

        return results

    def _apply_clustering(self, embeddings: np.ndarray, method: str) -> List[int]:
        """Apply final clustering to hybrid embeddings."""
        if method == 'hdbscan':
            try:
                from cuml.cluster import HDBSCAN as cuHDBSCAN
                has_cuml = True
            except ImportError:
                from hdbscan import HDBSCAN
                has_cuml = False

            args = self.config['hybrid']['hdbscan_args']

            if has_cuml and self.config['use_gpu']:
                clusterer = cuHDBSCAN(**args)
            else:
                clusterer = HDBSCAN(**args)

            return clusterer.fit_predict(embeddings)

        elif method == 'kmeans':
            try:
                from cuml.cluster import KMeans as cuKMeans
                has_cuml = True
            except ImportError:
                from sklearn.cluster import KMeans
                has_cuml = False

            args = self.config['hybrid']['kmeans_args']

            if has_cuml and self.config['use_gpu']:
                clusterer = cuKMeans(**args)
            else:
                clusterer = KMeans(**args)

            return clusterer.fit_predict(embeddings)

        elif method == 'agglomerative':
            from sklearn.cluster import AgglomerativeClustering

            args = self.config['hybrid']['agglomerative_args']
            clusterer = AgglomerativeClustering(**args)

            return clusterer.fit_predict(embeddings)

        else:
            raise ValueError(f"Unknown clustering method: {method}")

    def _extract_hybrid_keywords(self, documents: List[str], assignments: List[int]) -> Dict[int, List[str]]:
        """Extract keywords for hybrid cluster assignments."""
        from collections import Counter
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Use TF-IDF to find important words per cluster
        vectorizer = TfidfVectorizer(
            max_features=20000,
            stop_words='english',
            ngram_range=(1, 2),  # Use bigrams too
            min_df=2
        )

        X = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()

        keywords = {}
        unique_clusters = set(assignments)

        for cluster_id in unique_clusters:
            if cluster_id == -1:  # HDBSCAN noise points
                continue

            cluster_docs_indices = [i for i, label in enumerate(assignments) if label == cluster_id]

            if len(cluster_docs_indices) < 3:  # Skip very small clusters
                continue

            # Get TF-IDF scores for this cluster
            cluster_tfidf = X[cluster_docs_indices].mean(axis=0).A1
            top_indices = cluster_tfidf.argsort()[-15:][::-1]  # Top 15 words

            keywords[cluster_id] = [feature_names[i] for i in top_indices]

        return keywords

    def generate_visualizations(self, documents: List[str], baseline_results: Dict[str, Any]):
        """Generate optimized visualizations."""
        logger.info("🎨 Generating visualizations...")

        viz_engine = VisualizationEngine(
            output_dir=Path(self.config['figures_path']),
            style='optimal'  # Use optimized visual style
        )

        # Generate comprehensive visualizations
        try:
            # 1. Performance comparison
            viz_engine.plot_baseline_comparison(baseline_results, save_path='baseline_comparison.png')

            # 2. UMAP projections for each model
            for model_name, result in baseline_results.items():
                if 'error' in result:
                    continue

                # Get embeddings (use document embeddings if available)
                model_map = {
                    'top2vec': Top2VecModel,
                    'node2vec': Node2VecModel,
                    'lda': LDAModel,
                    'nmf': NMFModel,
                    'tfidf_kmeans': TFIDFKMeansModel
                }

                if model_name in model_map:
                    model = model_map[model_name](self.config['models'][model_name])
                    model.fit(documents)
                    embeddings = model.get_document_embeddings(documents)

                    viz_engine.plot_embeddings(
                        embeddings=embeddings,
                        labels=result['topic_assignments'],
                        title=f"{model_name.upper()} - UMAP Projection",
                        save_path=f"{model_name}_umap.png"
                    )

            logger.info("✓ Visualizations generated successfully")

        except Exception as e:
            logger.error(f"❌ Error generating visualizations: {str(e)}")

    def save_results(self):
        """Save comprehensive results."""
        output_path = Path(self.config['output_path'])

        try:
            # 1. Save detailed results as JSON
            results_file = output_path / "optimal_results.json"
            with open(results_file, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                json_results = self._serialize_results(self.results)
                json.dump(json_results, f, indent=2)

            # 2. Save summary as CSV
            self._save_summary_csv()

            # 3. Save experiment configuration
            config_file = output_path / "experiment_config.json"
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2, default=str)

            # 4. Save experiment summary
            summary = {
                'experiment_summary': self.monitor.get_summary(),
                'model_performance': self._extract_performance_summary(),
                'dataset': self.config['dataset'],
                'n_documents': self.config.get('n_documents', 'N/A')
            }

            summary_file = output_path / "experiment_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2, default=str)

            logger.info(f"📁 Results saved to {output_path}")

        except Exception as e:
            logger.error(f"❌ Error saving results: {str(e)}")

    def _serialize_results(self, obj: Any) -> Any:
        """Convert numpy arrays to lists for JSON serialization."""
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._serialize_results(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._serialize_results(v) for v in obj]
        elif isinstance(obj, (np.int64, np.int32, np.float64, np.float32)):
            return obj.item()
        else:
            return obj

    def _save_summary_csv(self):
        """Save performance summary as CSV."""
        import csv

        csv_file = Path(self.config['output_path']) / "optimal_comparison.csv"

        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'model', 'n_topics', 'train_time', 'silhouette_score',
                'davies_bouldin_score', 'calinski_harabasz_score',
                'coherence_score', 'coherence_type'
            ])

            for model_name, result in self.results.get('baseline', {}).items():
                if 'error' in result:
                    continue

                metrics = result['metrics']
                writer.writerow([
                    model_name,
                    result['n_topics'],
                    result['train_time'],
                    metrics.get('internal_silhouette', 'N/A'),
                    metrics.get('internal_davies_bouldin', 'N/A'),
                    metrics.get('internal_calinski_harabasz', 'N/A'),
                    metrics.get('coherence_score', 'N/A'),
                    metrics.get('coherence_type', 'N/A')
                ])

            # Add hybrid results if available
            for model_name, result in self.results.get('hybrid', {}).items():
                if 'error' in result:
                    continue

                metrics = result['metrics']
                writer.writerow([
                    model_name,
                    result['n_topics'],
                    'N/A',  # No separate training time for hybrid
                    metrics.get('internal_silhouette', 'N/A'),
                    metrics.get('internal_davies_bouldin', 'N/A'),
                    metrics.get('internal_calinski_harabasz', 'N/A'),
                    metrics.get('coherence_score', 'N/A'),
                    metrics.get('coherence_type', 'N/A')
                ])

    def _extract_performance_summary(self) -> Dict[str, Any]:
        """Extract performance summary for reporting."""
        summary = {}

        for model_name, result in self.results.get('baseline', {}).items():
            if 'error' in result:
                continue

            metrics = result['metrics']
            summary[model_name] = {
                'silhouette_score': metrics.get('internal_silhouette'),
                'davies_bouldin_score': metrics.get('internal_davies_bouldin'),
                'calinski_harabasz_score': metrics.get('internal_calinski_harabasz'),
                'coherence_score': metrics.get('coherence_score'),
                'n_topics': result['n_topics'],
                'train_time': result['train_time']
            }

        return summary


def main():
    """Main entry point for optimal experiment runner."""
    parser = argparse.ArgumentParser(description='Run optimal legal document clustering experiments')

    parser.add_argument('--dataset', type=str, default='acord',
                        choices=['acord', 'cuad'],
                        help='Dataset to use')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='Fraction of dataset to use (0.0 to 1.0)')
    parser.add_argument('--use-gpu', action='store_true',
                        help='Use GPU acceleration')
    parser.add_argument('--output', type=str, default='./results_optimal',
                        help='Output directory for results')
    parser.add_argument('--figures', type=str, default='./figures_optimal',
                        help='Directory for figure output')
    parser.add_argument('--skip-hybrid', action='store_true',
                        help='Skip hybrid experiments')
    parser.add_argument('--skip-visualization', action='store_true',
                        help='Skip generating visualizations')

    args = parser.parse_args()

    # Get optimal configuration
    config = get_config(
        dataset=args.dataset,
        use_gpu=args.use_gpu,
        data_fraction=args.fraction,
        data_path='./data',
        output_path=args.output,
        figures_path=args.figures
    )

    # Override config flags
    if args.skip_hybrid:
        config['hybrid']['enabled'] = False
    if args.skip_visualization:
        config['skip_visualization'] = True

    # Print configuration
    print("\n" + "="*60)
    print("OPTIMAL LEGAL DOCUMENT CLUSTERING EXPERIMENT")
    print("="*60)
    print_config(config)

    # Run experiment
    runner = OptimalExperimentRunner(config)
    results = runner.run_complete_experiment()

    # Print completion message
    print("\n" + "="*60)
    print("🎉 EXPERIMENT COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"📁 Results saved to: {config['output_path']}")
    print(f"📊 Figures saved to: {config['figures_path']}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
