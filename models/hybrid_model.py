"""
Correct Hybrid Model Implementation for Legal Document Clustering.
Based on original notebook: Node2Vec on Top2Vec bipartite graph.
"""

import numpy as np
import networkx as nx
from typing import List, Dict, Any, Tuple
import warnings
import time

from .base_model import BaseClusteringModel
from .node2vec_model import Node2VecModel


class HybridModel(BaseClusteringModel):
    """
    Hybrid model combining Top2Vec and Node2Vec.

    Implementation approach:
    1. Train Top2Vec to get topic vectors
    2. Build bipartite graph connecting documents to their top topics
    3. Run Node2Vec on this graph to learn structural embeddings
    4. Cluster the Node2Vec embeddings as final topics

    Based on original notebook construct_bipartite_graph approach.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize hybrid model.

        Args:
            config: Configuration dictionary with keys:
                - top2vec_config: Top2Vec configuration
                - node2vec_config: Node2Vec configuration
                - n_clusters: Number of clusters for final KMeans
                - use_gpu: Whether to use GPU acceleration
        """
        super().__init__(config)

        # Store sub-model configs
        self.top2vec_config = config.get('top2vec_config', {})
        self.node2vec_config = config.get('node2vec_config', {})
        self.n_clusters = config.get('n_clusters', 10)

        # Models will be stored after fitting
        self.top2vec_model = None
        self.node2vec_model = None
        self.kmeans_model = None
        self.G = None

    def fit(self, documents: List[str]) -> 'HybridModel':
        """
        Train hybrid model on documents.

        Args:
            documents: List of document texts

        Returns:
            self
        """
        try:
            from top2vec import Top2Vec
            Top2VecClass = Top2Vec
            model_type = "Top2Vec (Original)"
        except ImportError as e:
            print(f"Warning: Top2Vec import failed ({e}). Using Top2VecLite fallback.")
            try:
                from .top2vec_lite import Top2VecLite
                Top2VecClass = Top2VecLite
                model_type = "Top2VecLite (Fallback)"
            except ImportError as e2:
                raise ImportError(f"Neither Top2Vec nor Top2VecLite could be imported: {e2}")

        from sklearn.cluster import KMeans
        from sklearn.metrics.pairwise import cosine_similarity
        
        print("\n🔧 Training Hybrid Model (Top2Vec + Node2Vec)...")
        print(f"   Phase 1: Training {model_type} on {len(documents)} documents...")

        # Phase 1: Train Top2Vec
        start_time = time.time()

        # Use small parameters for speed, but effective
        self.top2vec_model = Top2VecClass(
            documents=documents,
            embedding_model=self.top2vec_config.get('embedding_model', 'all-MiniLM-L6-v2'),
            speed=self.top2vec_config.get('speed', 'learn'),
            workers=self.top2vec_config.get('workers', 4),
            umap_args=self.top2vec_config.get('umap_args', {'n_neighbors': 15, 'n_components': 10, 'min_dist': 0.1}),
            hdbscan_args=self.top2vec_config.get('hdbscan_args', {'min_cluster_size': 25, 'min_samples': 10}),
            min_count=self.top2vec_config.get('min_count', 3),
            verbose=True
        )

        top2vec_time = time.time() - start_time
        n_topics = len(self.top2vec_model.topic_vectors)
        print(f"   ✓ Top2Vec completed in {top2vec_time:.2f}s, found {n_topics} topics")

        # Phase 2: Build bipartite graph
        print("\n   Phase 2: Building bipartite graph (docs ↔ topics)...")
        start_time = time.time()

        self.G = self._construct_bipartite_graph(documents)
        print(f"   Graph node types: {set(nx.get_node_attributes(self.G, 'type').values())}")
        graph_time = time.time() - start_time
        print(f"   ✓ Graph built with {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")

        # Phase 3: Train Node2Vec on graph
        print("\n   Phase 3: Training Node2Vec on bipartite graph...")
        start_time = time.time()

        # Use the Node2VecModel class
        self.node2vec_model = Node2VecModel(self.node2vec_config)
        self.node2vec_model.fit(graph=self.G)
        self.node2vec_model.is_fitted = True  # Ensure flag is set
        print(f"   Node2Vec model fitted: {self.node2vec_model.is_fitted}")
        node2vec_time = time.time() - start_time
        print(f"   ✓ Node2Vec completed in {node2vec_time:.2f}s")

        # Phase 4: Get final cluster assignments
        print("\n   Phase 4: Clustering Node2Vec embeddings...")
        start_time = time.time()

        # Get embeddings for document nodes only
        doc_embeddings = self.get_document_embeddings(documents)

        # Use KMeans for final clustering (as in original notebook)
        # Determine number of clusters: use configured n_clusters, fallback to number of topics discovered by Top2Vec
        n_clusters = self.n_clusters if self.n_clusters else len(self.top2vec_model.topic_vectors)
        # Ensure n_clusters is reasonable
        if n_clusters > len(documents):
            n_clusters = max(2, len(documents) // 5)
            print(f"   Warning: n_clusters reduced to {n_clusters} (more than documents)")
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.kmeans_model.fit(doc_embeddings)

        kmeans_time = time.time() - start_time
        print(f"   ✓ KMeans clustering completed in {kmeans_time:.2f}s, {n_clusters} clusters")

        # Store configuration
        self.config['num_topics'] = n_clusters
        self.is_fitted = True

        total_time = top2vec_time + graph_time + node2vec_time + kmeans_time
        print(f"\n✅ Hybrid model training complete! Total time: {total_time:.2f}s")

        return self

    def _construct_bipartite_graph(self, documents: List[str]) -> nx.Graph:
        """
        Construct bipartite graph connecting documents to topics.

        Based on original notebook: construct_bipartite_graph function

        Args:
            documents: List of document texts

        Returns:
            NetworkX bipartite graph
        """
        G = nx.Graph()

        # Add document nodes (bipartite=0)
        for idx, _ in enumerate(documents):
            doc_node = f"doc_{idx}"
            G.add_node(doc_node, bipartite=0, type='document', index=idx)

        # Add topic nodes (bipartite=1)
        topic_vectors = self.top2vec_model.topic_vectors
        n_topics = len(topic_vectors)
        for topic_idx in range(n_topics):
            topic_node = f"topic_{topic_idx}"
            G.add_node(topic_node, bipartite=1, type='topic', index=topic_idx)

        # Try to get document-topic assignments directly from Top2Vec
        if hasattr(self.top2vec_model, 'get_documents_topics'):
            try:
                doc_scores, doc_topics, _ = self.top2vec_model.get_documents_topics(
                    doc_ids=list(range(len(documents)))
                )
                print(f"   Using Top2Vec document-topic assignments (shape: {doc_scores.shape})")
                # Connect each document to its assigned topic(s)
                for idx, topic_idx in enumerate(doc_topics):
                    doc_node = f"doc_{idx}"
                    topic_node = f"topic_{topic_idx}"
                    weight = doc_scores[idx, topic_idx] if doc_scores.shape == (len(documents), n_topics) else 1.0
                    G.add_edge(doc_node, topic_node, weight=weight)
                print(f"   Graph edges added: {G.number_of_edges()}")
                return G
            except Exception as e:
                print(f"   Failed to get Top2Vec document topics: {e}. Falling back to similarity method.")

        # Fallback: similarity-based graph construction
        from sklearn.metrics.pairwise import cosine_similarity

        # Get document vectors from Top2Vec (if available)
        if hasattr(self.top2vec_model, 'document_vectors'):
            doc_vectors = self.top2vec_model.document_vectors
            print(f"   Using Top2Vec document vectors (shape: {doc_vectors.shape})")
        else:
            # Fallback: use embedding model
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(self.top2vec_config.get('embedding_model', 'all-MiniLM-L6-v2'))
            print(f"   Encoding {len(documents)} documents (fallback)...")
            doc_vectors = embedder.encode(documents, show_progress_bar=False)
            print(f"   Document vectors shape: {doc_vectors.shape}")

        # Connect documents to their top topic
        print(f"   Calculating similarities for {len(documents)} documents...")
        for idx in range(len(documents)):
            if idx % 100 == 0 and idx > 0:
                print(f"     Processed {idx}/{len(documents)} documents...")

            # Get document vector
            doc_embedding = doc_vectors[idx]

            # Calculate similarity to all topics
            similarities = cosine_similarity([doc_embedding], topic_vectors)[0]

            # Connect to top topic (or multiple if above threshold)
            top_topic_idx = int(np.argmax(similarities))
            doc_node = f"doc_{idx}"
            topic_node = f"topic_{top_topic_idx}"

            G.add_edge(doc_node, topic_node, weight=similarities[top_topic_idx])

            # Optional: Connect to top-K topics for richer graph
            k = min(3, len(topic_vectors))
            if k > 1:
                top_k_idx = np.argsort(similarities)[-k:-1]  # Exclude top-1 already added
                for topic_idx in top_k_idx:
                    if similarities[topic_idx] > 0.3:  # Threshold
                        topic_node = f"topic_{int(topic_idx)}"
                        G.add_edge(doc_node, topic_node, weight=similarities[topic_idx])

        print(f"   Graph construction complete: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    def get_document_embeddings(self, documents: List[str]) -> np.ndarray:
        """
        Get document embeddings from Node2Vec model.

        Args:
            documents: List of document texts

        Returns:
            Document embeddings (array of shape [n_docs, dimensions])
        """
        if self.node2vec_model is None or not self.node2vec_model.is_fitted:
            raise ValueError("Node2Vec model must be fitted first")

        # Generate document node identifiers
        doc_nodes = [f"doc_{idx}" for idx in range(len(documents))]
        # Use Node2VecModel's get_document_embeddings method
        return self.node2vec_model.get_document_embeddings(doc_nodes)

    def get_topic_assignments(self, documents: List[str]) -> Tuple[np.ndarray, Dict[int, List[str]]]:
        """
        Get topic assignments and keywords.

        Args:
            documents: List of document texts

        Returns:
            Tuple of (topic_assignments, topic_keywords)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        # Get cluster assignments from KMeans
        doc_embeddings = self.get_document_embeddings(documents)
        topic_assignments = self.kmeans_model.predict(doc_embeddings)

        # Get topic keywords from Top2Vec topics
        topic_keywords = {}
        n_clusters = len(set(topic_assignments))

        print(f"   Extracting keywords for {n_clusters} clusters...")

        # For each cluster, get top words from associated Top2Vec topics
        for cluster_id in range(n_clusters):
            # Find documents in this cluster
            cluster_docs_indices = np.where(topic_assignments == cluster_id)[0]

            if len(cluster_docs_indices) == 0:
                topic_keywords[cluster_id] = []
                continue

            # Get their Top2Vec topic assignments
            cluster_top2vec_topics = []
            for doc_idx in cluster_docs_indices[:50]:  # Limit for efficiency
                # Get top topic for this document from Top2Vec
                doc_node = f"doc_{doc_idx}"
                neighbors = list(self.G.neighbors(doc_node))
                topic_nodes = [n for n in neighbors if n.startswith('topic_')]

                if topic_nodes:
                    # Get the highest weight edge
                    weights = [self.G[doc_node][topic].get('weight', 1.0) for topic in topic_nodes]
                    top_topic = topic_nodes[np.argmax(weights)]
                    topic_idx = int(top_topic.split('_')[1])
                    cluster_top2vec_topics.append(topic_idx)

            if cluster_top2vec_topics:
                # Get most common Top2Vec topics for this cluster
                from collections import Counter
                common_topics = Counter(cluster_top2vec_topics).most_common(3)

                # Extract keywords from these topics
                keywords = set()
                for topic_idx, _ in common_topics:
                    # Get top words from this Top2Vec topic
                    try:
                        words, _ = self.top2vec_model.get_topics(topic_idx)
                        top_words = words[:5] if hasattr(words, '__len__') else [words]
                        keywords.update(top_words if hasattr(top_words, '__iter__') else [top_words])
                    except:
                        pass

                topic_keywords[cluster_id] = list(keywords)[:10]
            else:
                topic_keywords[cluster_id] = []

        return topic_assignments, topic_keywords

    def reduce_topics(self, n_topics: int) -> None:
        """Reduce number of topics hierarchically."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        warnings.warn("Hybrid model does not support topic reduction. Refit with different n_clusters.")

    def get_document_topic_dist(self, document: str) -> np.ndarray:
        """
        Get topic distribution for a document.

        Args:
            document: Document text

        Returns:
            Topic distribution (soft clustering)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        # Get embedding
        embedding = self.get_document_embeddings([document])[0]

        # Get distances to cluster centers
        distances = np.linalg.norm(
            self.kmeans_model.cluster_centers_ - embedding,
            axis=1
        )

        # Convert to probabilities (inverse distance)
        probs = 1.0 / (1.0 + distances)
        probs = probs / probs.sum()

        return probs

