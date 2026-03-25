"""
论文图表生成脚本（网络图优化版）
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans
import pandas as pd
import sys
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300


class SafeLabelEncoder:
    def __init__(self):
        self.classes_ = np.array([])
        self.class_to_idx = {}
    
    def fit(self, labels):
        self.classes_ = np.unique(labels)
        self.class_to_idx = {label: idx for idx, label in enumerate(self.classes_)}
        return self
    
    def transform(self, labels):
        result = []
        for label in labels:
            if label in self.class_to_idx:
                result.append(self.class_to_idx[label])
            else:
                new_idx = len(self.classes_)
                self.classes_ = np.append(self.classes_, label)
                self.class_to_idx[label] = new_idx
                result.append(new_idx)
        return np.array(result)
    
    def fit_transform(self, labels):
        self.fit(labels)
        return self.transform(labels)


class FeatureNormalizer:
    def __init__(self):
        self.scaler = None
        self.feature_names = []
        self.feature_stats = {}
    
    def fit_transform(self, graphs):
        return graphs


setattr(sys.modules['__main__'], 'SafeLabelEncoder', SafeLabelEncoder)
setattr(sys.modules['__main__'], 'FeatureNormalizer', FeatureNormalizer)


def plot_network_topology(G, title, output_path, importance_scores=None):
    """网络拓扑图 - 使用更稳健的布局"""
    plt.figure(figsize=(12, 10), dpi=300)
    
    # 取度数最高的前 200 个节点（避免过度密集）
    if G.number_of_nodes() > 200:
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:200]
        G_plot = G.subgraph(top_nodes)
    else:
        G_plot = G
    
    if G_plot.number_of_nodes() < 2:
        print(f"  Skipped: {title} - too few nodes")
        return
    
    # 使用更稳定的布局
    try:
        pos = nx.spring_layout(G_plot, seed=42, k=3.0, iterations=100)
    except:
        pos = nx.circular_layout(G_plot)
    
    # 节点大小和颜色
    node_sizes = []
    node_colors = []
    node_alpha = []
    
    for node in G_plot.nodes():
        if importance_scores and node in importance_scores:
            size = 30 + 270 * importance_scores[node]
        else:
            total = G_plot.nodes[node].get('total_spent', 0)
            size = 30 + min(270, total / 300)
        node_sizes.append(size)
        
        ntype = G_plot.nodes[node].get('node_type', '')
        if ntype == 'CoreEnterprise':
            node_colors.append('#e41a1c')
            node_alpha.append(0.9)
        elif ntype == 'DistributionHub':
            node_colors.append('#377eb8')
            node_alpha.append(0.8)
        elif ntype == 'Asset':
            node_colors.append('#4daf4a')
            node_alpha.append(0.7)
        else:
            node_colors.append('#ff7f00')
            node_alpha.append(0.6)
    
    # 边
    edge_widths = []
    edge_colors = []
    for u, v, data in G_plot.edges(data=True):
        flow = data.get('actual_flow', 0)
        cap = data.get('capacity', 0)
        width = 0.5 + 2.5 * min(1.0, flow / 5000)
        edge_widths.append(width)
        if flow > cap:
            edge_colors.append('#e41a1c')
        else:
            edge_colors.append('#b0b0b0')
    
    # 绘制
    nx.draw_networkx_edges(G_plot, pos, edge_color=edge_colors, 
                           width=edge_widths, alpha=0.4)
    nx.draw_networkx_nodes(G_plot, pos, node_color=node_colors,
                           node_size=node_sizes, alpha=node_alpha,
                           edgecolors='white', linewidths=0.5)
    
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_flow_distribution(G, title, output_path):
    """资金流分布图"""
    flows = []
    for u, v, data in G.edges(data=True):
        f = data.get('actual_flow', 0)
        if f > 0:
            flows.append(f)
    
    plt.figure(figsize=(10, 6), dpi=300)
    
    counts, bins, patches = plt.hist(flows, bins=30, color='#377eb8', 
                                      edgecolor='white', alpha=0.8)
    
    plt.xlabel('Flow Amount ($)', fontsize=12)
    plt.ylabel('Number of Edges', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.3)
    
    if flows:
        mean_f = np.mean(flows)
        median_f = np.median(flows)
        plt.axvline(mean_f, color='#e41a1c', linestyle='--', alpha=0.7, label=f'Mean: ${mean_f:.0f}')
        plt.axvline(median_f, color='#4daf4a', linestyle=':', alpha=0.7, label=f'Median: ${median_f:.0f}')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_elbow_curve(df, output_path):
    """肘部图"""
    if 'Customer Latitude' not in df.columns or 'Customer Longitude' not in df.columns:
        return
    
    coords = df[['Customer Latitude', 'Customer Longitude']].dropna().values
    if len(coords) == 0 or len(coords) < 10:
        return
    if len(coords) > 5000:
        coords = coords[:5000]
    
    sse = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(coords)
        sse.append(kmeans.inertia_)
    
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(k_range, sse, 'o-', color='#377eb8', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Sum of Squared Errors (SSE)', fontsize=12)
    plt.title('Elbow Method for Optimal Cluster Number', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.4)
    
    sse_diff = np.diff(sse)
    if len(sse_diff) > 0:
        elbow_k = np.argmin(sse_diff) + 2
        plt.axvline(elbow_k, color='#e41a1c', linestyle='--', alpha=0.7)
        plt.annotate(f'k = {elbow_k}', xy=(elbow_k, sse[elbow_k-1]), 
                     xytext=(elbow_k+0.5, sse[elbow_k-1]*1.05),
                     arrowprops=dict(arrowstyle='->', color='#e41a1c'))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_global_connectivity(G_before, G_after, output_path):
    """全局连通性对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    for ax, G, title in zip(axes, [G_before, G_after], 
                            ['Before Optimization', 'After ISA-TS']):
        if G.number_of_nodes() > 300:
            degrees = dict(G.degree())
            top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:300]
            G_plot = G.subgraph(top_nodes)
        else:
            G_plot = G
        
        if G_plot.number_of_nodes() < 2:
            ax.text(0.5, 0.5, 'Insufficient nodes', ha='center', va='center')
            ax.set_title(title)
            ax.axis('off')
            continue
        
        try:
            pos = nx.spring_layout(G_plot, seed=42, k=2.5, iterations=80)
        except:
            pos = nx.circular_layout(G_plot)
        
        degrees = dict(G_plot.degree())
        if degrees:
            max_deg = max(degrees.values())
            node_sizes = [20 + 80 * min(1.0, d / max_deg) for d in degrees.values()]
        else:
            node_sizes = [30] * len(G_plot.nodes())
        
        nodes = nx.draw_networkx_nodes(G_plot, pos, ax=ax, node_color=degrees.values(),
                                        node_size=node_sizes, cmap='YlOrRd', alpha=0.8)
        nx.draw_networkx_edges(G_plot, pos, ax=ax, edge_color='#a0a0a0', width=0.5, alpha=0.4)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def generate_all_figures():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 60)
    print("Generating Paper Figures")
    print("=" * 60)
    
    figures_dir = os.path.join(script_dir, "paper_figures")
    os.makedirs(figures_dir, exist_ok=True)
    
    # 加载数据
    print("\n[Loading Data]")
    
    with open(os.path.join(script_dir, "supply_chain_pipeline_output.pkl"), 'rb') as f:
        pipeline_data = pickle.load(f)
    G_orig = pipeline_data['fine_graphs'][0]
    print(f"  Original: {G_orig.number_of_nodes()} nodes, {G_orig.number_of_edges()} edges")
    
    importance_scores = None
    topsis_file = os.path.join(script_dir, "entropy_topsis_results.pkl")
    if os.path.exists(topsis_file):
        with open(topsis_file, 'rb') as f:
            topsis_data = pickle.load(f)
        importance_scores = topsis_data.get('scores', {})
        print(f"  Scores: {len(importance_scores)} nodes")
    
    G_opt = None
    opt_file = os.path.join(script_dir, "optimized_graph_week1.pkl")
    if os.path.exists(opt_file):
        with open(opt_file, 'rb') as f:
            opt_data = pickle.load(f)
        G_opt = opt_data.get('optimized_graph', opt_data)
        print(f"  Optimized: {G_opt.number_of_nodes()} nodes, {G_opt.number_of_edges()} edges")
    
    data_file = os.path.join(script_dir, "data_archive", "DataCoSupplyChainDataset.csv")
    df = pd.read_csv(data_file, encoding='latin1') if os.path.exists(data_file) else None
    
    # 生成图表
    print("\n[Generating Figures]")
    
    plot_network_topology(G_orig, "Before Optimization", 
                          os.path.join(figures_dir, "fig_network_before.png"),
                          importance_scores)
    if G_opt:
        plot_network_topology(G_opt, "After ISA-TS Optimization", 
                              os.path.join(figures_dir, "fig_network_after.png"),
                              importance_scores)
    
    plot_flow_distribution(G_orig, "Flow Distribution Before Optimization",
                           os.path.join(figures_dir, "fig_flow_distribution_before.png"))
    if G_opt:
        plot_flow_distribution(G_opt, "Flow Distribution After ISA-TS",
                               os.path.join(figures_dir, "fig_flow_distribution_after.png"))
    
    if df is not None:
        plot_elbow_curve(df, os.path.join(figures_dir, "fig_elbow_curve.png"))
    
    if G_opt:
        plot_global_connectivity(G_orig, G_opt, 
                                 os.path.join(figures_dir, "fig_global_connectivity.png"))
    
    print("\n" + "=" * 60)
    print(f"Saved to: {figures_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    generate_all_figures()