"""
Data loading and preprocessing module for legal document clustering.
Supports ACORD and CUAD datasets with stratified sampling.
"""

import os
import json
import zipfile
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class LegalDataLoader:
    """Data loader for legal document datasets (ACORD and CUAD)."""

    def __init__(self, data_dir: str = "./data", seed: int = 42):
        """
        Initialize data loader.

        Args:
            data_dir: Directory to store/load datasets
            seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.seed = seed
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)

    def download_acord(self, force_download: bool = False) -> str:
        """
        Download and extract ACORD dataset.

        Args:
            force_download: Force re-download even if data exists

        Returns:
            Path to extracted dataset directory
        """
        dataset_url = "https://huggingface.co/datasets/theatticusproject/acord/resolve/main/ACORD%20Dataset%20%26%20ReadMe.zip"
        zip_path = self.data_dir / "ACORD_Dataset_ReadMe.zip"
        extract_dir = self.data_dir / "acord_dataset"

        if extract_dir.exists() and not force_download:
            print(f"ACORD dataset already exists at {extract_dir}")
            return str(extract_dir / "ACORD Dataset & ReadMe (external)")

        print(f"Downloading ACORD dataset...")
        import subprocess
        subprocess.run(["wget", "-q", "-O", str(zip_path), dataset_url], check=True)

        print(f"Extracting to {extract_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        # Handle nested structure
        nested_dir = extract_dir / "ACORD Dataset & ReadMe (external)"
        if not nested_dir.exists():
            # Find the actual extracted directory
            subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
            if subdirs:
                subdirs[0].rename(nested_dir)

        os.remove(zip_path)
        return str(nested_dir)

    def load_acord(self, data_fraction: float = 1.0,
                   create_classification: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Load ACORD dataset.

        Args:
            data_fraction: Fraction of data to use (for quick testing)
            create_classification: Whether to create labeled datasets

        Returns:
            Dictionary with keys: 'corpus', 'queries', 'qrels_train', 'qrels_valid', 'qrels_test',
            optionally 'train_classification', 'valid_classification', 'test_classification'
        """
        dataset_path = self.download_acord()

        # Load corpus and queries
        corpus_df = pd.read_json(os.path.join(dataset_path, "corpus.jsonl"), lines=True)
        queries_df = pd.read_json(os.path.join(dataset_path, "queries.jsonl"), lines=True)

        # Load qrels
        qrels_dir = os.path.join(dataset_path, "qrels")
        qrels = {
            "train": pd.read_csv(os.path.join(qrels_dir, "train.tsv"), sep="\t"),
            "valid": pd.read_csv(os.path.join(qrels_dir, "valid.tsv"), sep="\t"),
            "test": pd.read_csv(os.path.join(qrels_dir, "test.tsv"), sep="\t")
        }

        # Sample data if needed
        if data_fraction < 1.0:
            corpus_df = self._sample_df(corpus_df, data_fraction)
            for split in qrels:
                qrels[split] = self._sample_df(qrels[split], data_fraction)

        result = {
            "corpus": corpus_df,
            "queries": queries_df,
            "qrels_train": qrels["train"],
            "qrels_valid": qrels["valid"],
            "qrels_test": qrels["test"]
        }

        # Create classification datasets if requested
        if create_classification:
            classification = self._create_classification_datasets(
                corpus_df, queries_df, qrels
            )
            result.update(classification)

        return result

    def load_cuad(self, data_fraction: float = 1.0) -> Dict[str, pd.DataFrame]:
        """
        Load CUAD dataset from HuggingFace.

        Args:
            data_fraction: Fraction of data to use (for quick testing)

        Returns:
            Dictionary with train and test DataFrames
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Please install datasets: pip install datasets")

        print("Loading CUAD dataset from HuggingFace...")
        ds = load_dataset("alex-apostolo/filtered-cuad")

        train_df = ds["train"].to_pandas()
        test_df = ds["test"].to_pandas()

        # Sample if needed
        if data_fraction < 1.0:
            train_df = self._sample_df(train_df, data_fraction)
            test_df = self._sample_df(test_df, data_fraction)

        return {
            "train": train_df,
            "test": test_df
        }

    def create_unsupervised_dataset(self, corpus_df: pd.DataFrame,
                                    labeled_data: Optional[pd.DataFrame] = None,
                                    percentage: float = 0.5) -> Tuple[List[str], List[int]]:
        """
        Create unsupervised dataset with optional stratified sampling.

        Args:
            corpus_df: DataFrame with 'text' and '_id' columns
            labeled_data: Optional labeled data for stratified sampling
            percentage: Fraction of data to sample

        Returns:
            Tuple of (documents, indices)
        """
        if percentage == 1.0 or labeled_data is None:
            # Use all data
            docs = corpus_df["text"].tolist()
            indices = corpus_df.index.tolist()
            return docs, indices

        # Stratified sampling if labeled data provided
        if "label" in labeled_data.columns:
            train_df, _ = train_test_split(
                corpus_df, test_size=1-percentage,
                stratify=labeled_data["label"],
                random_state=self.seed
            )
        else:
            # Random sampling
            train_df, _ = train_test_split(
                corpus_df, test_size=1-percentage,
                random_state=self.seed
            )

        docs = train_df["text"].tolist()
        indices = train_df.index.tolist()
        return docs, indices

    def _sample_df(self, df: pd.DataFrame, fraction: float) -> pd.DataFrame:
        """Sample a fraction of dataframe."""
        if fraction >= 1.0:
            return df
        return df.sample(frac=fraction, random_state=self.seed).reset_index(drop=True)

    def _create_classification_datasets(self, corpus_df: pd.DataFrame,
                                       queries_df: pd.DataFrame,
                                       qrels: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Create classification datasets from qrels, queries, and corpus."""

        def create_dataset(qrels_df: pd.DataFrame) -> pd.DataFrame:
            """Create a single classification dataset."""
            merged = pd.merge(
                qrels_df,
                queries_df,
                left_on="query-id",
                right_on="_id",
                suffixes=("_qrels", "_queries")
            )
            merged = pd.merge(
                merged,
                corpus_df,
                left_on="corpus-id",
                right_on="_id",
                suffixes=("", "_corpus")
            )

            # Extract category from metadata
            def get_category(metadata):
                if isinstance(metadata, dict) and 'category' in metadata:
                    return metadata['category']
                return None

            return pd.DataFrame({
                'corpus_id': merged['corpus-id'],
                'text': merged['text'],
                'label': merged['metadata'].apply(get_category)
            }).dropna(subset=['label'])

        # Create datasets for each split
        datasets = {}
        for split in ["train", "valid", "test"]:
            if split in qrels:
                datasets[f"{split}_classification"] = create_dataset(qrels[split])

        return datasets

    def get_dataset_info(self, datasets: Dict[str, pd.DataFrame]) -> str:
        """Get summary information about loaded datasets."""
        info = ["Dataset Information:", "=" * 50]

        for name, df in datasets.items():
            if isinstance(df, pd.DataFrame):
                info.append(f"{name}: {len(df)} documents")
                if 'label' in df.columns:
                    n_labels = df['label'].nunique()
                    info.append(f"  - Labels: {n_labels} unique categories")
                    info.append(f"  - Example labels: {df['label'].value_counts().head(3).to_dict()}")

        return "\n".join(info)


# Convenience functions
def load_all_datasets(data_dir: str = "./data",
                     datasets: List[str] = ["acord", "cuad"],
                     data_fraction: float = 1.0) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Load multiple datasets at once.

    Args:
        data_dir: Base directory for data
        datasets: List of dataset names ("acord", "cuad")
        data_fraction: Fraction of data to load

    Returns:
        Dictionary mapping dataset names to their data
    """
    loader = LegalDataLoader(data_dir=data_dir)
    all_data = {}

    for dataset_name in datasets:
        if dataset_name == "acord":
            all_data[dataset_name] = loader.load_acord(
                data_fraction=data_fraction,
                create_classification=True
            )
        elif dataset_name == "cuad":
            all_data[dataset_name] = loader.load_cuad(data_fraction=data_fraction)

    return all_data
