"""
Results comparison and analysis utility for both ACORD and CUAD datasets.
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np


class ResultsComparator:
    """Compare results across datasets and models."""

    def __init__(self, results_dir: str = "./results"):
        """
        Initialize comparator.

        Args:
            results_dir: Base directory containing results
        """
        self.results_dir = Path(results_dir)

    def load_dataset_results(self, dataset: str) -> Dict[str, Any]:
        """
        Load results for a dataset.

        Args:
            dataset: Dataset name ('acord', 'cuad')

        Returns:
            Dictionary with results and config
        """
        dataset_dir = self.results_dir / f"{dataset}_full"

        if not dataset_dir.exists():
            print(f"Results not found for {dataset}")
            return None

        results = {}

        # Load comparison CSV
        csv_path = dataset_dir / "baseline_comparison.csv"
        if csv_path.exists():
            results['comparison'] = pd.read_csv(csv_path)

        # Load detailed results
        json_path = dataset_dir / "baseline_results.json"
        if json_path.exists():
            with open(json_path, 'r') as f:
                results['detailed'] = json.load(f)

        # Load config
        config_path = dataset_dir / "experiment_config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                results['config'] = json.load(f)

        return results

    def compare_across_datasets(self, datasets: List[str] = None) -> pd.DataFrame:
        """
        Compare model performance across datasets.

        Args:
            datasets: List of dataset names. If None, uses all available.

        Returns:
            DataFrame with comparison across datasets
        """
        if datasets is None:
            datasets = ['acord', 'cuad']

        all_results = []

        for dataset in datasets:
            results = self.load_dataset_results(dataset)

            if results is None or 'comparison' not in results:
                continue

            df = results['comparison']
            df['dataset'] = dataset

            # Add dataset size info if available
            if 'detailed' in results and 'hybrid' in results['detailed']:
                # Try to get document count from hybrid model
                hybrid_data = results['detailed']['hybrid']
                if 'topic_assignments' in hybrid_data:
                    n_docs = len(hybrid_data['topic_assignments'])
                    df['n_documents'] = n_docs

            all_results.append(df)

        if not all_results:
            print("No results found for any dataset")
            return pd.DataFrame()

        return pd.concat(all_results, ignore_index=True)

    def generate_comparison_table(self, output_path: str = None) -> pd.DataFrame:
        """
        Generate a formatted comparison table like in the paper.

        Args:
            output_path: Optional path to save the table

        Returns:
            Formatted DataFrame
        """
        comparison_df = self.compare_across_datasets()

        if comparison_df.empty:
            return comparison_df

        # Pivot to have models as rows and datasets as columns
        metrics = ['internal_silhouette', 'internal_davies_bouldin', 'internal_calinski_harabasz']

        # Select key metrics
        key_metrics = comparison_df[['dataset', 'model'] + metrics].copy()

        # Format for paper-like table
        results_pivot = key_metrics.pivot(index='model', columns='dataset', values='internal_silhouette')

        # Add rankings
        for dataset in results_pivot.columns:
            if dataset in results_pivot:
                results_pivot[f'{dataset}_rank'] = results_pivot[dataset].rank(ascending=False, method='min')

        if output_path:
            results_pivot.to_csv(output_path)
            print(f"Comparison table saved to {output_path}")

        return results_pivot

    def calculate_improvement(self, dataset: str, model1: str, model2: str) -> Dict[str, float]:
        """
        Calculate performance improvement between two models.

        Args:
            dataset: Dataset name
            model1: First model (baseline)
            model2: Second model (improved)

        Returns:
            Dictionary with improvement metrics
        """
        results = self.load_dataset_results(dataset)

        if results is None or 'comparison' not in results:
            return {}

        df = results['comparison']
        model1_row = df[df['model'] == model1].iloc[0]
        model2_row = df[df['model'] == model2].iloc[0]

        improvement = {}
        for metric in ['internal_silhouette', 'internal_calinski_harabasz']:
            if metric in model1_row and metric in model2_row:
                base = model1_row[metric]
                improved = model2_row[metric]
                if pd.notna(base) and pd.notna(improved) and base > 0:
                    improvement[metric] = ((improved - base) / base) * 100

        return improvement

    def generate_summary_report(self, output_dir: str = None) -> str:
        """
        Generate a comprehensive summary report.

        Args:
            output_dir: Directory to save report

        Returns:
            Report as formatted string
        """
        report = []
        report.append("=" * 80)
        report.append("LEGAL DOCUMENT CLUSTERING - COMPREHENSIVE RESULTS")
        report.append("=" * 80)

        # Load results for both datasets
        acord_results = self.load_dataset_results('acord')
        cuad_results = self.load_dataset_results('cuad')

        if acord_results:
            report.append("\n" + "=" * 80)
            report.append("ACORD DATASET")
            report.append("=" * 80)
            report.append(self._format_dataset_results(acord_results))

        if cuad_results:
            report.append("\n" + "=" * 80)
            report.append("CUAD DATASET")
            report.append("=" * 80)
            report.append(self._format_dataset_results(cuad_results))

        # Add comparison
        report.append("\n" + "=" * 80)
        report.append("CROSS-DATASET COMPARISON")
        report.append("=" * 80)

        comparison = self.compare_across_datasets()
        if not comparison.empty:
            report.append("\nSilhouette Scores by Dataset:")
            pivot = self.generate_comparison_table()
            report.append(str(pivot))

        report_text = "\n".join(report)

        if output_dir:
            output_path = Path(output_dir) / "comprehensive_results_summary.txt"
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"\nReport saved to: {output_path}")

        return report_text

    def _format_dataset_results(self, results: Dict[str, Any]) -> str:
        """Format results for a single dataset."""
        lines = []

        if 'comparison' not in results:
            return "No comparison data available"

        df = results['comparison']

        # Sort by silhouette score
        df_sorted = df.sort_values('internal_silhouette', ascending=False)

        lines.append("\nModel Performance (by Silhouette Score):")
        lines.append("-" * 80)

        for idx, row in df_sorted.iterrows():
            model = row['model'].upper()
            silhouette = row.get('internal_silhouette', 'N/A')
            db_index = row.get('internal_davies_bouldin', 'N/A')
            ch_score = row.get('internal_calinski_harabasz', 'N/A')
            n_topics = row.get('n_topics', 'N/A')
            train_time = row.get('train_time', 'N/A')

            lines.append(f"{model:<15} | Silhouette: {silhouette:.4f} | "
                        f"DB Index: {db_index:.4f} | CH Score: {ch_score:.2f} | "
                        f"Topics: {n_topics} | Time: {train_time:.1f}s")

        # Get best model
        best_model = df_sorted.iloc[0]
        lines.append("\n" + "-" * 80)
        lines.append(f"🏆 Best Model: {best_model['model'].upper()} "
                    f"(Silhouette: {best_model['internal_silhouette']:.4f})")

        # Calculate hybrid improvement
        if 'hybrid' in df['model'].values and 'nmf' in df['model'].values:
            improvement = self.calculate_improvement(
                df.iloc[0]['dataset'] if 'dataset' in df.columns else 'unknown',
                'nmf', 'hybrid'
            )
            if 'internal_silhouette' in improvement:
                lines.append(f"\nHybrid vs NMF Improvement: {improvement['internal_silhouette']:+.1f}%")

        return "\n".join(lines)


# Convenience function
def compare_all_results(results_dir: str = "./results"):
    """Generate and print comprehensive comparison."""
    comparator = ResultsComparator(results_dir)
    report = comparator.generate_summary_report()
    print(report)
    return report


if __name__ == "__main__":
    # Run comparison
    report = compare_all_results()
    print("\nComparison complete!")
