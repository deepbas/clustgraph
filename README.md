# Legal Document Clustering - Modular Implementation

This repository contains a modular Python implementation for reproducing the results from the paper "Hybrid Topic-Semantic Labeling and Graph Embeddings for Unsupervised Legal Document Clustering".

## Overview

The codebase implements:

- **Baseline models**: LDA, NMF, TF-IDF + KMeans
- **Hybrid approach**: Combining Top2Vec and Node2Vec embeddings
- **Evaluation framework**: Internal and external clustering metrics
- **Visualization tools**: UMAP projections and bipartite graph plots

## Project Structure

```
legal_doc_clustering/
├── models/                    # Model implementations
│   ├── top2vec_model.py      # Top2Vec implementation
│   ├── node2vec_model.py     # Node2Vec implementation
│   └── baseline_models.py    # LDA, NMF, TF-IDF+KMeans
├── evaluation/                # Evaluation metrics
│   └── metrics.py            # Clustering evaluation
├── visualization/            # Plotting utilities
│   └── plots.py              # UMAP and graph plots
├── utils/                    # Utility functions
│   └── device_utils.py       # CPU/GPU management
├── config.py                 # Configuration management
├── data_loader.py            # Data loading utilities
├── main.py                   # Main driver script
├── requirements.txt          # Dependencies
└── requirements-cu.txt       # GPU dependencies
```

## Installation

### Basic Installation (CPU only)

```bash
cd /home/deepak/Desktop/Ryan/legal_doc_clustering
pip install -r requirements.txt
```

### GPU Installation (Optional)

For GPU acceleration, ensure CUDA 11.x is installed, then:

```bash
# Install CuML for GPU acceleration
conda install -c rapidsai -c conda-forge cuml cuml-dev

# Install GPU-specific requirements
pip install -r requirements-cu.txt
```

Verify GPU setup:
```bash
python -m legal_doc_clustering.utils.device_utils
```

## Quick Start

### Run Experiments

```bash
# Run with ACORD dataset (CPU)
python main.py --dataset acord --fraction 0.5

# Run with CUAD dataset (GPU)
python main.py --dataset cuad --gpu --fraction 1.0

# Custom configuration
python main.py --dataset acord --gpu --output ./my_results --figures ./my_figures
```

### Command Line Options

- `--dataset`: Dataset to use (`acord` or `cuad`)
- `--gpu`: Enable GPU acceleration
- `--fraction`: Fraction of data to use (0.0 to 1.0)
- `--output`: Output directory for results
- `--figures`: Figures directory for plots
- `--skip-visualization`: Skip generating visualizations

## Configuration

The module uses a centralized configuration system. Edit `config.py` to modify:

- Model parameters
- Evaluation settings
- Visualization options
- Data paths

Get configuration for your setup:

```python
from config import get_config

config = get_config(dataset="acord", use_gpu=True, data_fraction=0.5)
```

## Usage Examples


### 1. Hybrid Model

```python
from models import Top2VecModel, Node2VecModel

# Train Top2Vec
top2vec = Top2VecModel(config)
top2vec.fit(documents)

# Get topic assignments for graph construction
topic_assignments, _ = top2vec.get_topic_assignments(documents)
n_topics = top2vec.get_num_topics()

# Build graph edges
document_topic_edges = [(i, int(topic_assignments[i]))
                       for i in range(len(documents))]

# Train Node2Vec
node2vec = Node2VecModel(config)
node2vec.build_graph(document_topic_edges, len(documents), n_topics)
node2vec.fit()

# Create hybrid embeddings
t2v_embeddings = top2vec.get_document_embeddings(documents)
n2v_embeddings = node2vec.get_document_embeddings()

# Concatenate
hybrid_embeddings = np.concatenate([t2v_embeddings, n2v_embeddings], axis=1)
```

### 3. Evaluation

```python
from evaluation.metrics import ClusteringEvaluator

# Evaluate model
evaluator = ClusteringEvaluator(use_gpu=True)
results = evaluator.evaluate_all(
    embeddings=embeddings,
    cluster_labels=cluster_assignments,
    true_labels=true_labels,  # If available
    topic_keywords=topic_keywords,
    documents=documents
)

# Print formatted results
from evaluation.metrics import print_results
print_results(results)
```

### 4. Visualization

```python
from visualization.plots import ClusterVisualizer

visualizer = ClusterVisualizer()

# 2D UMAP projection
fig = visualizer.plot_umap_2d(
    embeddings=hybrid_embeddings,
    cluster_labels=cluster_assignments,
    topic_labels=topic_labels
)

# Bipartite graph
fig = visualizer.plot_bipartite_graph(
    document_topic_edges=edges,
    n_documents=len(documents),
    n_topics=n_topics,
    topic_labels=topic_labels
)
```

## Dataset Support

### ACORD Dataset

Legal contract clauses for classification and clustering.

- **Downloaded from**: HuggingFace
- **Format**: JSONL files with corpus, queries, and qrels
- **Usage**: Set `dataset="acord"` in config

### CUAD Dataset

Contract Understanding Atticus Dataset for legal NLP.

- **Downloaded from**: HuggingFace
- **Format**: HuggingFace dataset format
- **Usage**: Set `dataset="cuad"` in config

## CPU/GPU Toggle

The codebase automatically handles CPU/GPU selection:

```python
from utils.device_utils import set_compute_mode

# Use GPU if available
device_manager = set_compute_mode(use_gpu=True)

# Use CPU only
device_manager = set_compute_mode(use_gpu=False)

print(device_manager)  # Shows device info
```

GPU acceleration is supported for:
- Top2Vec (via CuML UMAP/HDBSCAN)
- Node2Vec (via PyTorch Geometric)
- Evaluation metrics (via CuML)

## Simulating Original Paper Results

To reproduce the key results from the paper:

```bash
# ACORD dataset experiments
python main.py --dataset acord --fraction 0.5 --gpu

# CUAD dataset experiments
python main.py --dataset cuad --fraction 1.0 --gpu

# All visualizations and metrics will be saved to output directories
```

The code implements the same preprocessing, model architectures, and evaluation metrics as described in the paper, with modular components for easy experimentation.

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce `--fraction` or use CPU mode
2. **Import errors**: Ensure all dependencies are installed
3. **Slow performance**: Use GPU acceleration for large datasets

### GPU Requirements

- CUDA 11.x or higher
- NVIDIA GPU with 8GB+ VRAM recommended
- Install via `conda` for best CuML compatibility

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{legal_clustering_2026,
  title={Hybrid Topic-Semantic Labeling and Graph Embeddings for Unsupervised Legal Document Clustering},
  author={Bastola, Deepak and Choi, Woohyeok},
  journal={TBD},
  year={TBD}
}
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For questions or issues, please open an issue on the GitHub repository.
