#!/usr/bin/env python3
"""
Script to run the REAL Hybrid Model (Top2Vec -> Bipartite Graph -> Node2Vec).
This addresses the discrepancy between the notebooks and the previous main scripts.
"""

import os
import sys
import argparse
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data_loader_optimal import LegalDataLoaderOptimal
from models import HybridModel
from evaluation.metrics import ClusteringEvaluator

def compute_all_metrics(documents, true_labels, pred_labels, topic_keywords, embeddings, evaluation_config):
    """Wrapper for ClusteringEvaluator."""
    evaluator = ClusteringEvaluator(use_gpu=False) # Config passed elsewhere or defaults
    return evaluator.evaluate_all(
        embeddings=embeddings,
        cluster_labels=pred_labels,
        true_labels=true_labels,
        topic_keywords=topic_keywords,
        documents=documents
    )

def main():
    parser = argparse.ArgumentParser(description='Run Hybrid Legal Document Clustering')
    parser.add_argument('--dataset', type=str, default='acord', choices=['acord', 'cuad'])
    parser.add_argument('--fraction', type=float, default=0.8, help='Sampling fraction')
    parser.add_argument('--gpu', action='store_true', help='Use GPU')
    parser.add_argument('--output', type=str, default='./results_hybrid_real')
    
    args = parser.parse_args()
    
    print(f"🚀 Running Hybrid Model (Real Implementation) on {args.dataset}")
    print(f"   Fraction: {args.fraction}")
    print(f"   GPU: {args.gpu}")
    
    # Get configuration
    config = get_config(
        dataset=args.dataset,
        use_gpu=args.gpu,
        data_fraction=args.fraction,
        output_path=args.output
    )
    
    # Prepare Hybrid Model configuration
    # We need to restructure the config to match HybridModel expectations
    dataset_cfg = config['dataset_config']
    hybrid_cfg = {
        'top2vec_config': dataset_cfg['top2vec'],
        'node2vec_config': dataset_cfg['node2vec'],
        'n_clusters': 25, # Default from config HYBRID_CONFIG
        'use_gpu': args.gpu
    }
    
    # Ensure sub-configs have GPU flag
    hybrid_cfg['top2vec_config']['use_gpu'] = args.gpu
    hybrid_cfg['node2vec_config']['use_gpu'] = args.gpu
    
    # Load Data
    print("\n📂 Loading Data...")
    loader = LegalDataLoaderOptimal(dataset_cfg)
    if args.dataset == 'acord':
        documents, metadata = loader.load_acord(args.fraction)
    else:
        documents, metadata = loader.load_cuad(args.fraction)
        
    print(f"   Loaded {len(documents)} documents")
    
    # Validate documents (simple check)
    documents = [d for d in documents if len(d) > 50]
    print(f"   {len(documents)} valid documents after filtering")
    
    # Train Hybrid Model
    print("\n🧠 Training Hybrid Model...")
    start_time = time.time()
    
    model = HybridModel(hybrid_cfg)
    model.fit(documents)
    
    train_time = time.time() - start_time
    print(f"   Training completed in {train_time:.2f}s")
    
    # Evaluate
    print("\nMw Evaluating...")
    try:
        # Get predictions
        topic_assignments, topic_keywords = model.get_topic_assignments(documents)
        embeddings = model.get_document_embeddings(documents)
        
        # Create dummy labels if real ones aren't available easily
        # (For ACORD, we might be able to get them from metadata if loader provided them)
        true_labels = None
        if 'category' in metadata.columns:
             true_labels = pd.Categorical(metadata['category']).codes.tolist()
        elif 'contract_type' in metadata.columns:
             true_labels = pd.Categorical(metadata['contract_type']).codes.tolist()
        
        metrics = compute_all_metrics(
            documents=documents,
            true_labels=true_labels,
            pred_labels=topic_assignments,
            topic_keywords=topic_keywords,
            embeddings=embeddings,
            evaluation_config=config['evaluation']
        )
        
        print("\n📊 Evaluation Results:")
        for k, v in metrics.items():
            print(f"   {k}: {v}")
            
        # Save results
        os.makedirs(args.output, exist_ok=True)
        results = {
            'metrics': metrics,
            'n_topics': len(topic_keywords),
            'train_time': train_time,
            'config': hybrid_cfg
        }
        
        # Serialize for JSON
        def default(o):
            if isinstance(o, (np.int64, np.int32, np.float64, np.float32)):
                return o.item()
            return str(o)
            
        with open(os.path.join(args.output, 'hybrid_results.json'), 'w') as f:
            json.dump(results, f, indent=2, default=default)
            
        print(f"\n✅ Results saved to {args.output}")
        
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
