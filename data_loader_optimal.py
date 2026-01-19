"""
Enhanced data loader for legal document clustering with optimal preprocessing.
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LegalDataLoaderOptimal:
    """Enhanced data loader with optimal preprocessing for legal documents."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize data loader.

        Args:
            config: Configuration dictionary with preprocessing parameters
        """
        self.config = config
        self.preprocessing_config = config.get('preprocessing', {})

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text with legal document-specific cleaning.

        Args:
            text: Raw text to preprocess

        Returns:
            Cleaned text
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Store original for debugging
        original_text = text

        # Convert to lowercase if configured
        if self.preprocessing_config.get('lowercase', True):
            text = text.lower()

        # Legal document specific: preserve section numbers and citations
        # Replace patterns like "Section 3.2(a)" with placeholders
        section_pattern = r'(section\s*\d+(?:\.\d+)*(?:\([a-z]\))*)'
        section_matches = re.findall(section_pattern, text, re.IGNORECASE)
        for i, match in enumerate(section_matches):
            text = text.replace(match, f' SECTION_PLACEHOLDER_{i} ')

        # Preserve citations (e.g., "Smith v. Jones, 123 F.3d 456")
        citation_pattern = r'\d+\s+[A-Za-z\.]+\s+\d+'
        text = re.sub(citation_pattern, ' CITATION_PLACEHOLDER ', text)

        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove special characters but preserve legal symbols
        if self.preprocessing_config.get('remove_punctuation', True):
            # Keep periods for sentence boundaries and % for percentages
            text = re.sub(r'[^\w\s\._%SECTION_PLACEHOLDERCITATION_PLACEHOLDER]', ' ', text)

        # Remove numbers (except in placeholders)
        if self.preprocessing_config.get('remove_numbers', True):
            text = re.sub(r'\b\d+\b', '', text)

        # Remove extra whitespace again
        text = re.sub(r'\s+', ' ', text)

        # Restore section numbers and citations
        for i, match in enumerate(section_matches):
            text = text.replace(f'SECTION_PLACEHOLDER_{i}', match)

        # Restore citations (simplified - in practice would need exact restoration)
        text = text.replace('CITATION_PLACEHOLDER', 'CITATION')

        # Remove stopwords
        if self.preprocessing_config.get('remove_stopwords', True):
            import nltk
            try:
                from nltk.corpus import stopwords
                stop_words = set(stopwords.words('english'))
                # Keep legal-specific stopwords that carry meaning
                legal_terms = {'court', 'law', 'section', 'agreement', 'contract', 'party', 'parties'}
                stop_words = stop_words - legal_terms

                words = text.split()
                filtered_words = [w for w in words if w.lower() not in stop_words]
                text = ' '.join(filtered_words)
            except:
                logger.warning("NLTK stopwords not available, skipping stopword removal")

        # Filter by word length
        min_len = self.preprocessing_config.get('min_word_length', 3)
        max_len = self.preprocessing_config.get('max_word_length', 50)
        words = text.split()
        filtered_words = [w for w in words if min_len <= len(w) <= max_len]
        text = ' '.join(filtered_words)

        # Final cleaning
        text = text.strip()

        # Log significant changes
        if len(text) < len(original_text) * 0.5:
            logger.debug(f"Significant text reduction: {len(original_text)} -> {len(text)} chars")

        return text if text else original_text.strip()

    def load_acord(self, data_fraction: float = 1.0) -> Tuple[List[str], pd.DataFrame]:
        """
        Load ACORD dataset with optimal preprocessing.

        Args:
            data_fraction: Fraction of data to load (0.0 to 1.0)

        Returns:
            Tuple of (documents, metadata_df)
        """
        import json

        dataset_path = Path("data/acord_dataset")
        output_file = dataset_path / "acord_contracts.json"
        
        # Check for corpus.jsonl in likely locations
        possible_corpus_paths = [
            dataset_path / "corpus.jsonl",
            dataset_path / "ACORD Dataset & ReadMe (external)" / "corpus.jsonl"
        ]
        
        corpus_file = None
        for path in possible_corpus_paths:
            if path.exists():
                corpus_file = path
                break

        if not output_file.exists() and not corpus_file:
             # Try to download if nothing exists
             logger.info("ACORD dataset not found, attempting download...")
             try:
                 self.download_acord()
                 # Recheck for corpus file
                 for path in possible_corpus_paths:
                    if path.exists():
                        corpus_file = path
                        break
             except Exception as e:
                 logger.error(f"Download failed: {e}")

        if not output_file.exists():
            if corpus_file and corpus_file.exists():
                logger.info(f"Loading raw ACORD dataset from {corpus_file}...")
                documents = []
                metadata = []
                
                # Load raw jsonl
                raw_data = pd.read_json(corpus_file, lines=True)
                
                # Sample if fraction < 1.0
                if data_fraction < 1.0:
                    raw_data = raw_data.sample(frac=data_fraction, random_state=42)
                
                for _, row in raw_data.iterrows():
                    text = row.get('text', '')
                    if text:
                        processed = self.preprocess_text(text)
                        if processed:
                            documents.append(processed)
                            metadata.append({
                                'contract_type': 'Unknown', # Corpus doesn't have metadata usually, only text
                                'original_length': len(text),
                                'processed_length': len(processed)
                            })
                
                logger.info(f"✓ Loaded {len(documents)} ACORD documents from corpus.jsonl")
                return documents, pd.DataFrame(metadata)
            else:
                logger.error("Could not find corpus.jsonl and acord_contracts.json does not exist.")
                return [], pd.DataFrame()

        logger.info("Loading ACORD dataset from disk...")
        with open(output_file, 'r') as f:
            data = json.load(f)

        documents = []
        metadata = []

        # Sample if fraction < 1.0
        total_docs = len(data)
        n_docs = int(total_docs * data_fraction)
        if data_fraction < 1.0:
            indices = np.random.choice(total_docs, n_docs, replace=False)
            data = [data[i] for i in indices]

        for item in data:
            # Extract text from nested structure
            doc_text = self._extract_acord_text(item)

            # Apply preprocessing
            processed_text = self.preprocess_text(doc_text)

            if processed_text:  # Only add non-empty documents
                documents.append(processed_text)
                metadata.append({
                    'contract_type': item.get('data', {}).get('Contract', 'Unknown'),
                    'file_name': item.get('file_name', 'unknown'),
                    'original_length': len(doc_text),
                    'processed_length': len(processed_text)
                })

        logger.info(f"✓ Loaded {len(documents)} ACORD documents")

        return documents, pd.DataFrame(metadata)

    def _extract_acord_text(self, item: Dict) -> str:
        """Extract text from ACORD data structure."""
        try:
            # Handle different ACORD formats
            if isinstance(item, dict):
                if 'data' in item:
                    data = item['data']
                    if 'Full Contract Text' in data:
                        return data['Full Contract Text']
                    elif 'contract_text' in data:
                        return data['contract_text']
                    else:
                        # Combine available fields
                        text_fields = []
                        for key, value in data.items():
                            if isinstance(value, str) and len(value) > 50:
                                text_fields.append(value)
                        return ' '.join(text_fields) if text_fields else str(data)
                else:
                    return str(item)
            else:
                return str(item)
        except Exception as e:
            logger.error(f"Error extracting ACORD text: {e}")
            return str(item)

    def load_cuad(self, data_fraction: float = 1.0) -> Tuple[List[str], pd.DataFrame]:
        """
        Load CUAD dataset with optimal preprocessing.

        Args:
            data_fraction: Fraction of data to load (0.0 to 1.0)

        Returns:
            Tuple of (documents, metadata_df)
        """
        from datasets import load_dataset

        logger.info("📂 Loading CUAD dataset...")

        try:
            # Load dataset
            ds = load_dataset("alex-apostolo/filtered-cuad")

            # Convert to DataFrame
            df = pd.DataFrame(ds['train'])

            # Sample if fraction < 1.0
            if data_fraction < 1.0:
                df = df.sample(frac=data_fraction, random_state=42)

            documents = []
            metadata = []

            for _, row in df.iterrows():
                # Extract text from relevant fields
                doc_text = self._extract_cuad_text(row)

                # Apply preprocessing
                processed_text = self.preprocess_text(doc_text)

                if processed_text:
                    documents.append(processed_text)
                    metadata.append({
                        'contract_name': row.get('name', 'Unknown'),
                        'contract_type': row.get('contract_type', 'Unknown'),
                        'company': row.get('company', 'Unknown'),
                        'original_length': len(doc_text),
                        'processed_length': len(processed_text),
                        'answers': row.get('answers', {})
                    })

            logger.info(f"✓ Loaded {len(documents)} CUAD documents")
            return documents, pd.DataFrame(metadata)

        except Exception as e:
            logger.error(f"Error loading CUAD dataset: {e}")
            return [], pd.DataFrame()

    def _extract_cuad_text(self, row: pd.Series) -> str:
        """Extract text from CUAD data structure."""
        text_fields = []

        # Try different field names
        for field in ['text', 'contract', 'document', 'content', 'agreement']:
            if field in row and isinstance(row[field], str):
                text_fields.append(row[field])

        # Add title if available
        if 'title' in row and isinstance(row['title'], str):
            text_fields.insert(0, row['title'])

        # Add company/name if available
        for field in ['company', 'name', 'contract_name']:
            if field in row and isinstance(row[field], str):
                text_fields.insert(0, row[field])

        return ' '.join(text_fields) if text_fields else str(row.to_dict())

    def download_acord(self, force_download: bool = False) -> str:
        """Download ACORD dataset from Hugging Face."""
        import requests
        import zipfile
        import io

        dataset_url = "https://huggingface.co/datasets/theatticusproject/acord/resolve/main/ACORD%20Dataset%20%26%20ReadMe.zip"
        dataset_path = Path("data/acord_dataset")

        if dataset_path.exists() and not force_download:
            logger.info("ACORD dataset already exists")
            return str(dataset_path)

        logger.info("📥 Downloading ACORD dataset...")
        os.makedirs(dataset_path, exist_ok=True)

        try:
            response = requests.get(dataset_url, stream=True)
            response.raise_for_status()

            # Extract zip file
            with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
                zip_ref.extractall(dataset_path)

            logger.info(f"✓ Downloaded ACORD dataset to {dataset_path}")
            return str(dataset_path)

        except Exception as e:
            logger.error(f"Error downloading ACORD dataset: {e}")
            raise

    def load_all_datasets(self, datasets: List[str], data_fraction: float = 1.0) -> Dict[str, Tuple[List[str], pd.DataFrame]]:
        """
        Load multiple datasets.

        Args:
            datasets: List of dataset names ('acord', 'cuad')
            data_fraction: Fraction of data to load from each dataset

        Returns:
            Dictionary mapping dataset names to (documents, metadata) tuples
        """
        all_data = {}

        for dataset_name in datasets:
            logger.info(f"\n=== Loading {dataset_name.upper()} Dataset ===")

            if dataset_name == "acord":
                documents, metadata = self.load_acord(data_fraction)
            elif dataset_name == "cuad":
                documents, metadata = self.load_cuad(data_fraction)
            else:
                logger.warning(f"Unknown dataset: {dataset_name}")
                continue

            all_data[dataset_name] = (documents, metadata)
            logger.info(f"✓ Loaded {len(documents)} documents from {dataset_name}")

        return all_data

    def validate_documents(self, documents: List[str], min_length: int = 100) -> Tuple[List[str], List[int]]:
        """
        Validate and filter documents.

        Args:
            documents: List of documents
            min_length: Minimum character length

        Returns:
            Tuple of (valid_documents, removed_indices)
        """
        valid_docs = []
        removed_indices = []

        for i, doc in enumerate(documents):
            if len(doc) >= min_length:
                valid_docs.append(doc)
            else:
                removed_indices.append(i)

        if removed_indices:
            logger.warning(f"Removed {len(removed_indices)} documents shorter than {min_length} characters")

        return valid_docs, removed_indices

    def analyze_dataset(self, documents: List[str], metadata: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Analyze dataset characteristics.

        Args:
            documents: List of documents
            metadata: Optional metadata DataFrame

        Returns:
            Dictionary with dataset statistics
        """
        import json

        stats = {
            'n_documents': len(documents),
            'total_characters': sum(len(doc) for doc in documents),
            'mean_length': np.mean([len(doc) for doc in documents]),
            'std_length': np.std([len(doc) for doc in documents]),
            'min_length': min(len(doc) for doc in documents),
            'max_length': max(len(doc) for doc in documents),
        }

        # Calculate vocabulary statistics
        all_text = ' '.join(documents)
        words = all_text.split()
        stats['total_words'] = len(words)
        stats['unique_words'] = len(set(words))
        stats['vocabulary_richness'] = stats['unique_words'] / stats['total_words']

        # Analyze document type distribution if metadata available
        if metadata is not None and 'contract_type' in metadata.columns:
            stats['contract_types'] = metadata['contract_type'].value_counts().to_dict()

        logger.info("Dataset Analysis:")
        logger.info(f"  Documents: {stats['n_documents']:,}")
        logger.info(f"  Total words: {stats['total_words']:,}")
        logger.info(f"  Unique words: {stats['unique_words']:,}")
        logger.info(f"  Vocabulary richness: {stats['vocabulary_richness']:.3f}")
        logger.info(f"  Avg document length: {stats['mean_length']:.1f} characters")

        return stats
