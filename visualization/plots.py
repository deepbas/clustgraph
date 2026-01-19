"""
Visualization module for legal document clustering results.
Includes UMAP projections, cluster visualizations, and bipartite graph plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Any, Tuple, Optional
import warnings


class ClusterVisualizer:
    """Visualizer for clustering results."""

    def __init__(self, style: str = 'whitegrid', fig_dir: str = './figures'):
        """
        Initialize visualizer.

        Args:
            style: Seaborn style ('whitegrid', 'darkgrid', etc.)
            fig_dir: Directory to save figures
        """
        import seaborn as sns
        sns.set_style(style)
        self.fig_dir = fig_dir
        import os
        os.makedirs(fig_dir, exist_ok=True)

    def plot_umap_2d(self, embeddings: np.ndarray,
                    cluster_labels: np.ndarray,
                    topic_labels: Optional[List[str]] = None,
                    title: str = "Document Clusters (2D UMAP)",
                    show_legend: bool = True,
                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot 2D UMAP projection of document clusters.

        Args:
            embeddings: Document embeddings
            cluster_labels: Cluster assignments
            topic_labels: Human-readable topic labels
            title: Plot title
            show_legend: Whether to show legend
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        try:
            import umap.umap_ as umap
        except ImportError:
            raise ImportError("Please install umap-learn: pip install umap-learn")

        # Compute UMAP projection
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.1,
            metric='cosine',
            random_state=42
        )
        proj_2d = reducer.fit_transform(embeddings)

        # Create figure
        fig, ax = plt.subplots(figsize=(16, 12), dpi=300)

        # Get colormap
        n_clusters = len(set(cluster_labels))
        cmap = plt.get_cmap('tab20' if n_clusters > 10 else 'tab10', n_clusters)

        # Plot points
        scatter = ax.scatter(
            proj_2d[:, 0], proj_2d[:, 1],
            c=cluster_labels,
            cmap=cmap,
            s=100,  # Larger points
            alpha=0.85,
            edgecolors='black',
            linewidth=1.0
        )

        # Add topic labels
        if topic_labels:
            self._add_topic_labels_2d(ax, proj_2d, cluster_labels, topic_labels, cmap)

        # Add colorbar
        if show_legend:
            cbar = plt.colorbar(scatter, shrink=0.75, pad=0.03, ax=ax)
            cbar.set_label('Cluster ID', fontsize=12)
            cbar.set_ticks(range(n_clusters))
            cbar.set_ticklabels([str(i) for i in range(n_clusters)])

        # Styling
        ax.set_title(title, fontsize=18, pad=20)
        ax.set_xlabel('UMAP Dimension 1', fontsize=14)
        ax.set_ylabel('UMAP Dimension 2', fontsize=14)
        ax.grid(False)

        plt.tight_layout()

        # Save if requested
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"Saved 2D UMAP plot to {save_path}")

        return fig

    def _add_topic_labels_2d(self, ax, proj_2d: np.ndarray,
                           cluster_labels: np.ndarray,
                           topic_labels: List[str],
                           cmap) -> None:
        """Add topic labels to 2D UMAP plot."""
        from collections import defaultdict
        import textwrap

        n_clusters = len(set(cluster_labels))
        label_positions = []
        padding = 0.4

        for cid in range(n_clusters):
            pts = proj_2d[cluster_labels == cid]
            if len(pts) == 0:
                continue

            centroid = pts.mean(axis=0)

            # Calculate spread for offset
            if len(pts) > 1:
                x_rng = np.ptp(pts[:, 0])
                y_rng = np.ptp(pts[:, 1])
                spread = max(x_rng, y_rng) * 0.7
            else:
                spread = 0.5

            offset = max(0.6, spread * 1.2)

            # Find best label position
            angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            best_pos, best_score = centroid, -np.inf

            for angle in angles:
                pos = (centroid[0] + offset * np.cos(angle),
                       centroid[1] + offset * np.sin(angle))

                # Score based on distance to other labels
                score = 0
                for existing in label_positions:
                    dist = np.hypot(pos[0] - existing[0], pos[1] - existing[1])
                    if dist > padding:
                        score += dist

                # Score based on distance to cluster points
                dists = np.hypot(*(pts.T - np.array(pos)[:, None]))
                score += np.min(dists) * 2

                if score > best_score:
                    best_score, best_pos = score, pos

            label_positions.append(best_pos)

            # Add label
            wrapped_label = textwrap.fill(topic_labels[cid], width=15)
            ax.text(
                best_pos[0], best_pos[1], wrapped_label,
                fontsize=10, fontweight='bold',
                ha='center', va='center',
                color=cmap(cid),
                bbox=dict(
                    facecolor='white',
                    alpha=0.6,
                    edgecolor=cmap(cid),
                    boxstyle='round,pad=0.3',
                    linewidth=1.5
                ),
                zorder=10
            )

    def plot_umap_3d(self, embeddings: np.ndarray,
                    cluster_labels: np.ndarray,
                    topic_labels: Optional[List[str]] = None,
                    title: str = "Document Clusters (3D UMAP)",
                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot 3D UMAP projection of document clusters.

        Args:
            embeddings: Document embeddings
            cluster_labels: Cluster assignments
            topic_labels: Human-readable topic labels
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        try:
            import umap.umap_ as umap
        except ImportError:
            raise ImportError("Please install umap-learn: pip install umap-learn")

        # Compute UMAP projection
        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=30,
            min_dist=0.1,
            metric='cosine',
            random_state=42
        )
        proj_3d = reducer.fit_transform(embeddings)

        # Create figure
        fig = plt.figure(figsize=(12, 10), dpi=300)
        fig.patch.set_facecolor('white')

        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')

        # Get colormap
        n_clusters = len(set(cluster_labels))
        cmap = plt.get_cmap('tab20' if n_clusters > 10 else 'tab10', n_clusters)

        # Plot points
        scatter = ax.scatter(
            proj_3d[:, 0], proj_3d[:, 1], proj_3d[:, 2],
            c=cluster_labels,
            cmap=cmap,
            s=80,
            alpha=0.85,
            edgecolors='black',
            linewidths=0.8
        )

        # Add topic labels
        if topic_labels:
            self._add_topic_labels_3d(ax, proj_3d, cluster_labels, topic_labels, cmap)

        # Add colorbar
        cbar = plt.colorbar(scatter, shrink=0.75, pad=0.02, ax=ax)
        cbar.set_label('Cluster ID', fontsize=12)

        # Styling
        ax.set_title(title, fontsize=18, pad=20)
        ax.set_xlabel('UMAP Dimension 1', fontsize=14)
        ax.set_ylabel('UMAP Dimension 2', fontsize=14)
        ax.set_zlabel('UMAP Dimension 3', fontsize=14)

        plt.tight_layout()

        # Save if requested
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"Saved 3D UMAP plot to {save_path}")

        return fig

    def _add_topic_labels_3d(self, ax, proj_3d: np.ndarray,
                           cluster_labels: np.ndarray,
                           topic_labels: List[str],
                           cmap) -> None:
        """Add topic labels to 3D UMAP plot."""
        n_clusters = len(set(cluster_labels))

        for cid in range(n_clusters):
            pts3 = proj_3d[cluster_labels == cid]
            if len(pts3) == 0:
                continue

            centroid = pts3.mean(axis=0)

            ax.text(
                centroid[0], centroid[1], centroid[2],
                topic_labels[cid],
                fontsize=10, fontweight='bold',
                color=cmap(cid),
                backgroundcolor='white',
                ha='center', va='center',
                zorder=15
            )

    def plot_bipartite_graph(self, document_topic_edges: List[Tuple[int, int]],
                           n_documents: int,
                           n_topics: int,
                           topic_labels: Optional[List[str]] = None,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot bipartite document-topic graph.

        Args:
            document_topic_edges: List of (doc_id, topic_id) edges
            n_documents: Number of document nodes
            n_topics: Number of topic nodes
            topic_labels: Human-readable topic labels
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        import networkx as nx

        # Build graph
        G = nx.Graph()

        # Add document nodes
        doc_nodes = [f"doc_{i}" for i in range(n_documents)]
        for node in doc_nodes:
            G.add_node(node, bipartite=0, node_type='document')

        # Add topic nodes
        topic_nodes = [f"topic_{i}" for i in range(n_topics)]
        for i, node in enumerate(topic_nodes):
            G.add_node(node, bipartite=1, node_type='topic')
            if topic_labels:
                G.nodes[node]['label'] = topic_labels[i]

        # Add edges
        for doc_id, topic_id in document_topic_edges:
            G.add_edge(f"doc_{doc_id}", f"topic_{topic_id}")

        # Create layout
        pos = {}
        x_docs = np.linspace(0, 1, n_documents)
        for i, node in enumerate(doc_nodes):
            pos[node] = (x_docs[i], 1.0)

        x_topics = np.linspace(0, 1, n_topics)
        for i, node in enumerate(topic_nodes):
            pos[node] = (x_topics[i], 0.0)

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

        # Draw document nodes (gray)
        doc_color = (0.5, 0.5, 0.5, 0.3)
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=doc_nodes,
            node_color=[doc_color] * len(doc_nodes),
            node_size=40,
            edgecolors='black',
            linewidths=0.3,
            alpha=0.3,
            ax=ax
        )

        # Draw topic nodes (colored)
        import matplotlib.cm as cm
        cmap = cm.get_cmap('tab20' if n_topics > 10 else 'tab10', n_topics)
        topic_colors = {
            node: (cmap(i)[0], cmap(i)[1], cmap(i)[2], 0.8)
            for i, node in enumerate(topic_nodes)
        }

        nx.draw_networkx_nodes(
            G, pos,
            nodelist=topic_nodes,
            node_color=[topic_colors[node] for node in topic_nodes],
            node_size=200,
            edgecolors='black',
            linewidths=1.0,
            alpha=0.9,
            ax=ax
        )

        # Draw edges
        edge_colors = []
        for u, v in G.edges():
            if 'topic' in v:
                topic_idx = int(v.split('_')[1])
                base = cmap(topic_idx)
                edge_colors.append((base[0], base[1], base[2], 0.15))

        nx.draw_networkx_edges(
            G, pos,
            edgelist=list(G.edges()),
            edge_color=edge_colors,
            width=0.8,
            alpha=0.15,
            ax=ax
        )

        # Add topic labels
        if topic_labels:
            for i, node in enumerate(topic_nodes):
                x, y = pos[node]
                ax.text(
                    x, y - 0.025,
                    topic_labels[i],
                    fontsize=8,
                    rotation=45,
                    ha='right',
                    va='top',
                    alpha=0.9
                )

        # Legend
        from matplotlib.patches import Patch
        doc_patch = Patch(color=doc_color, label='Document (all gray)')
        topic_patch = Patch(
            color=topic_colors[topic_nodes[0]],
            label='Topic Nodes (colored)'
        )

        ax.legend(
            handles=[doc_patch, topic_patch],
            loc='upper center',
            ncol=2,
            frameon=True,
            fontsize=10,
            title='Node Types',
            title_fontsize=12
        )

        ax.set_title(
            'ACORD Bipartite Graph: Documents ↔ Topics',
            fontsize=14, fontweight='bold'
        )
        ax.axis('off')

        plt.tight_layout()

        # Save if requested
        if save_path:
            plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
            print(f"Saved bipartite graph to {save_path}")

        return fig

    def plot_documents_per_topic(self, topic_assignments: np.ndarray,
                               topic_labels: Optional[List[str]] = None,
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot bar chart of documents per topic.

        Args:
            topic_assignments: Topic assignments for documents
            topic_labels: Human-readable topic labels
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        from collections import Counter
        import matplotlib.cm as cm

        # Count documents per topic
        counts = Counter(topic_assignments)
        sorted_topics = sorted(counts.items())
        topic_ids = [t[0] for t in sorted_topics]
        counts = [t[1] for t in sorted_topics]

        # Create labels
        if topic_labels:
            labels = [topic_labels[i] for i in topic_ids]
        else:
            labels = [f'Topic {i}' for i in topic_ids]

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

        # Get colors
        n_topics = len(topic_ids)
        cmap = cm.get_cmap('tab20' if n_topics > 10 else 'tab10', n_topics)
        bar_colors = [cmap(i) for i in range(n_topics)]

        # Plot bars
        bars = ax.bar(
            x=range(n_topics),
            height=counts,
            color=bar_colors,
            edgecolor='black',
            alpha=0.85
        )

        # Set labels
        ax.set_xticks(range(n_topics))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Number of Documents', fontsize=12)
        ax.set_title('Documents per Topic', fontsize=14, fontweight='bold')

        # Annotate bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max(counts) * 0.01,
                str(count),
                ha='center',
                va='bottom',
                fontsize=8
            )

        plt.tight_layout()

        # Save if requested
        if save_path:
            plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
            print(f"Saved documents per topic plot to {save_path}")

        return fig

    def save_all_visualizations(self, model_name: str, results_dict: Dict[str, Any],
                               embeddings: np.ndarray, cluster_labels: np.ndarray,
                               topic_labels: Optional[List[str]] = None) -> None:
        """
        Save all visualizations for a model.

        Args:
            model_name: Name of the model
            results_dict: Dictionary with results
            embeddings: Document embeddings
            cluster_labels: Cluster assignments
            topic_labels: Human-readable topic labels
        """
        import os

        # Create model directory
        model_dir = os.path.join(self.fig_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        # 2D UMAP
        self.plot_umap_2d(
            embeddings, cluster_labels, topic_labels,
            title=f"{model_name} - 2D UMAP",
            save_path=os.path.join(model_dir, 'umap_2d.png')
        )

        # 3D UMAP
        self.plot_umap_3d(
            embeddings, cluster_labels, topic_labels,
            title=f"{model_name} - 3D UMAP",
            save_path=os.path.join(model_dir, 'umap_3d.png')
        )

        # Documents per topic
        self.plot_documents_per_topic(
            cluster_labels, topic_labels,
            save_path=os.path.join(model_dir, 'docs_per_topic.pdf')
        )

        print(f"Saved all visualizations for {model_name} to {model_dir}")
