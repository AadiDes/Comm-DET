import torch
import os
import sys
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from utils.load_data import load_data
import argparse
import seaborn as sns
from matplotlib.colors import LogNorm

from DGI import DeepGraphInfomax
from model import Encoder, Summarizer, corruption, cluster_net
from GLAttCD import GLAttCD, EnhancedGLAttCD

parser = argparse.ArgumentParser(description="Community Detection Visualization")
parser.add_argument('--dataset', type=str, default="cora", help='Dataset name')
parser.add_argument('--hidden', type=int, default=512, help='Hidden dimension')
parser.add_argument('--output_dir', type=str, default="figures", 
                    help='Directory to save output figures')
parser.add_argument('--clustertemp', type=float, default=20, 
                    help='Temperature parameter for clustering')
parser.add_argument('--K', type=int, default=7, help='Initial number of partitions')
parser.add_argument('--use_louvain', action='store_true', default=True,
                    help='Whether to use Louvain for the enhanced model')
parser.add_argument('--mod_weight', type=float, default=1.0,
                    help='Weight for modularity loss')
parser.add_argument('--ce_weight', type=float, default=0.5,
                    help='Weight for cross-entropy loss')
parser.add_argument('--dbi_weight', type=float, default=0.1,
                    help='Weight for DBI loss')
args = parser.parse_args()

# Define model paths
dgi_path = 'models/dgi.pkl'
glattcd_path = 'models/glattcd.pkl'
enhanced_path = f'models/enhanced{"_no_louvain" if not args.use_louvain else ""}.pkl'

# Make sure output directory exists
os.makedirs(args.output_dir, exist_ok=True)

# Load data
data = load_data("./", args.dataset, "tensor", "npy", "npy", False, False, False, None)
feat = data.feature.type(torch.float32)
A = data.adj
adj = torch.tensor(A).type(torch.float32)
indices = np.where(A == 1)
indices_array = np.array(indices)
edge = torch.tensor(indices_array)
graph = nx.from_numpy_array(A)

# Get ground truth labels
ground_truth_labels = data.label

# Get communities for the model
structure_community = nx.community.louvain_communities(graph, resolution=0.3, threshold=1e-09, seed=123)
structure_community_node_number = [len(i) for i in structure_community]
mean_size = np.mean(structure_community_node_number)
std_deviation = np.std(structure_community_node_number)
threshold = mean_size + 0.5*std_deviation
selected_communities = [community for community in structure_community if len(community) > threshold]
args.K = len(selected_communities)

# Setup device
device = torch.device('cpu')
num_features = feat.shape[1]
hidden_size = args.hidden
num_classes = len(set(data.label.tolist() if torch.is_tensor(data.label) else data.label.tolist()))

# Initialize models
# DGI model
dgi_model = DeepGraphInfomax(
    hidden_channels=hidden_size,
    encoder=Encoder(num_features, hidden_size),
    summary=Summarizer(),
    corruption=corruption,
    args=args,
    cluster=cluster_net
).to(device)

# GLAttCD model
glattcd_model = GLAttCD(
    feature_dim=num_features,
    hidden_dim=hidden_size,
    args=args
).to(device)

# Enhanced GLAttCD model
enhanced_model = EnhancedGLAttCD(
    feature_dim=num_features,
    hidden_dim=hidden_size,
    num_classes=num_classes,
    args=args
).to(device)

# Load model weights
try:
    dgi_model.load_state_dict(torch.load(dgi_path, map_location=device))
    print("DGI model loaded successfully")
except Exception as e:
    print(f"Error loading DGI model: {e}")
    sys.exit(1)

try:
    glattcd_model.load_state_dict(torch.load(glattcd_path, map_location=device))
    print("GLAttCD model loaded successfully")
except Exception as e:
    print(f"Error loading GLAttCD model: {e}")
    sys.exit(1)

try:
    enhanced_model.load_state_dict(torch.load(enhanced_path, map_location=device))
    print("Enhanced GLAttCD model loaded successfully")
except Exception as e:
    print(f"Error loading Enhanced GLAttCD model: {e}")
    sys.exit(1)

# Move everything to the device
feat = feat.to(device)
edge = edge.to(device)
adj = adj.to(device)

# Get embeddings and community assignments
dgi_model.eval()
glattcd_model.eval()
enhanced_model.eval()

with torch.no_grad():
    # DGI embeddings and clusters
    dgi_emb, _, dgi_r, _ = dgi_model(feat, edge, selected_communities)
    dgi_emb = dgi_emb.cpu()
    dgi_r = dgi_r.cpu()
    dgi_assign = dgi_r.argmax(dim=1)
    
    # GLAttCD embeddings and clusters
    glattcd_emb, _, glattcd_r, _ = glattcd_model(feat, edge, selected_communities)
    glattcd_emb = glattcd_emb.cpu()
    glattcd_r = glattcd_r.cpu()
    glattcd_assign = glattcd_r.argmax(dim=1)
    
    # Enhanced GLAttCD embeddings and clusters
    use_louvain = args.use_louvain
    communities = selected_communities if use_louvain else None
    enhanced_emb, _, enhanced_r, _, _ = enhanced_model(feat, edge, communities, use_louvain)
    enhanced_emb = enhanced_emb.cpu()
    enhanced_r = enhanced_r.cpu()
    enhanced_assign = enhanced_r.argmax(dim=1)

# For consistent visualization, use the same TSNE projection for all models
# Use the enhanced model's embeddings for the projection since it should have the best representation
reducer = TSNE(n_components=2, perplexity=30, random_state=42)
node_emb_2d = reducer.fit_transform(enhanced_emb.numpy())
node_positions = {i: node_emb_2d[i] for i in range(len(node_emb_2d))}

# Create side-by-side comparison visualization (2x2 grid)
fig, axes = plt.subplots(2, 2, figsize=(20, 16))

# Flatten axes for easier indexing
axes = axes.flatten()

# Plot ground truth (top left)
for i, j in zip(*indices):
    axes[0].plot(
        [node_positions[i][0], node_positions[j][0]],
        [node_positions[i][1], node_positions[j][1]],
        color="gray",
        alpha=0.2,
        linewidth=0.5,
        zorder=1,
    )

for label_id in np.unique(ground_truth_labels):
    label_indices = np.where(ground_truth_labels == label_id)[0]
    axes[0].scatter(
        node_emb_2d[label_indices, 0],
        node_emb_2d[label_indices, 1],
        label=f"Class {label_id}",
        alpha=0.7,
        edgecolors="black",
        zorder=2,
    )
axes[0].set_title("Ground Truth Communities", fontsize=16)
axes[0].legend(fontsize=10)

# Plot DGI communities (top right)
for i, j in zip(*indices):
    axes[1].plot(
        [node_positions[i][0], node_positions[j][0]],
        [node_positions[i][1], node_positions[j][1]],
        color="gray",
        alpha=0.2,
        linewidth=0.5,
        zorder=1,
    )

for cluster_id in np.unique(dgi_assign):
    cluster_indices = np.where(dgi_assign == cluster_id)[0]
    axes[1].scatter(
        node_emb_2d[cluster_indices, 0],
        node_emb_2d[cluster_indices, 1],
        label=f"Cluster {cluster_id}",
        alpha=0.7,
        edgecolors="black",
        zorder=2,
    )
axes[1].set_title("DGI Model Communities", fontsize=16)
axes[1].legend(fontsize=10)

# Plot GLAttCD communities (bottom left)
for i, j in zip(*indices):
    axes[2].plot(
        [node_positions[i][0], node_positions[j][0]],
        [node_positions[i][1], node_positions[j][1]],
        color="gray",
        alpha=0.2,
        linewidth=0.5,
        zorder=1,
    )

for cluster_id in np.unique(glattcd_assign):
    cluster_indices = np.where(glattcd_assign == cluster_id)[0]
    axes[2].scatter(
        node_emb_2d[cluster_indices, 0],
        node_emb_2d[cluster_indices, 1],
        label=f"Cluster {cluster_id}",
        alpha=0.7,
        edgecolors="black",
        zorder=2,
    )
axes[2].set_title("GLAttCD Model Communities", fontsize=16)
axes[2].legend(fontsize=10)

# Plot Enhanced GLAttCD communities (bottom right)
for i, j in zip(*indices):
    axes[3].plot(
        [node_positions[i][0], node_positions[j][0]],
        [node_positions[i][1], node_positions[j][1]],
        color="gray",
        alpha=0.2,
        linewidth=0.5,
        zorder=1,
    )

for cluster_id in np.unique(enhanced_assign):
    cluster_indices = np.where(enhanced_assign == cluster_id)[0]
    axes[3].scatter(
        node_emb_2d[cluster_indices, 0],
        node_emb_2d[cluster_indices, 1],
        label=f"Cluster {cluster_id}",
        alpha=0.7,
        edgecolors="black",
        zorder=2,
    )
louvain_status = "with Louvain" if args.use_louvain else "without Louvain"
axes[3].set_title(f"Enhanced GLAttCD Model Communities ({louvain_status})", fontsize=16)
axes[3].legend(fontsize=10)

plt.tight_layout()
compare_fig_path = os.path.join(args.output_dir, "model_comparison.png")
plt.savefig(compare_fig_path, dpi=300)
print(f'Saved the comparison visualization to {compare_fig_path}', file=sys.stderr)

# Print statistics for comparison
print(f"Number of ground truth communities: {len(np.unique(ground_truth_labels))}")
print(f"Number of communities by DGI: {len(np.unique(dgi_assign))}")
print(f"Number of communities by GLAttCD: {len(np.unique(glattcd_assign))}")
print(f"Number of communities by Enhanced GLAttCD: {len(np.unique(enhanced_assign))}")

# Create confusion matrix visualizations
def create_confusion_matrix(ground_truth, predictions, gt_classes=None, pred_classes=None):
    """
    Create a confusion matrix between ground truth and predicted communities
    """
    # Convert to numpy arrays if they are torch tensors
    if torch.is_tensor(ground_truth):
        ground_truth = ground_truth.cpu().numpy()
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    
    if gt_classes is None:
        gt_classes = np.unique(ground_truth)
    if pred_classes is None:
        pred_classes = np.unique(predictions)
    
    # Initialize confusion matrix
    conf_matrix = np.zeros((len(gt_classes), len(pred_classes)))
    
    # Fill confusion matrix
    for i, gt_class in enumerate(gt_classes):
        for j, pred_class in enumerate(pred_classes):
            # Count how many instances of gt_class were classified as pred_class
            conf_matrix[i, j] = np.sum((ground_truth == gt_class) & (predictions == pred_class))
    
    return conf_matrix, gt_classes, pred_classes

# Get unique classes from all sources
gt_classes = np.unique(ground_truth_labels)
dgi_classes = np.unique(dgi_assign)
glattcd_classes = np.unique(glattcd_assign)
enhanced_classes = np.unique(enhanced_assign)

# Create confusion matrices
dgi_cm, _, _ = create_confusion_matrix(ground_truth_labels, dgi_assign, gt_classes, dgi_classes)
glattcd_cm, _, _ = create_confusion_matrix(ground_truth_labels, glattcd_assign, gt_classes, glattcd_classes)
enhanced_cm, _, _ = create_confusion_matrix(ground_truth_labels, enhanced_assign, gt_classes, enhanced_classes)

# Normalize confusion matrices by row (ground truth class)
dgi_cm_norm = dgi_cm / dgi_cm.sum(axis=1, keepdims=True)
glattcd_cm_norm = glattcd_cm / glattcd_cm.sum(axis=1, keepdims=True)
enhanced_cm_norm = enhanced_cm / enhanced_cm.sum(axis=1, keepdims=True)

# Set up figure for confusion matrices
plt.figure(figsize=(20, 6))

# Plot DGI confusion matrix
plt.subplot(1, 3, 1)
sns.heatmap(dgi_cm_norm, annot=True, fmt='.2f', cmap='Blues', 
            xticklabels=dgi_classes, yticklabels=gt_classes)
plt.xlabel('DGI Cluster')
plt.ylabel('Ground Truth Class')
plt.title('DGI Confusion Matrix')

# Plot GLAttCD confusion matrix
plt.subplot(1, 3, 2)
sns.heatmap(glattcd_cm_norm, annot=True, fmt='.2f', cmap='Blues', 
            xticklabels=glattcd_classes, yticklabels=gt_classes)
plt.xlabel('GLAttCD Cluster')
plt.ylabel('Ground Truth Class')
plt.title('GLAttCD Confusion Matrix')

# Plot Enhanced GLAttCD confusion matrix
plt.subplot(1, 3, 3)
sns.heatmap(enhanced_cm_norm, annot=True, fmt='.2f', cmap='Blues', 
            xticklabels=enhanced_classes, yticklabels=gt_classes)
plt.xlabel('Enhanced GLAttCD Cluster')
plt.ylabel('Ground Truth Class')
plt.title('Enhanced GLAttCD Confusion Matrix')

plt.tight_layout()
confusion_path = os.path.join(args.output_dir, "confusion_matrices.png")
plt.savefig(confusion_path, dpi=300)
print(f'Saved the confusion matrices to {confusion_path}', file=sys.stderr)

# Create a Sankey diagram visualization of community assignments
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import pandas as pd
    
    # Function to create Sankey data
    def create_sankey_data(source_labels, target_labels, source_name, target_name):
        df = pd.DataFrame({
            'source': source_labels,
            'target': target_labels
        })
        
        # Count occurrences of each source-target pair
        flow_counts = df.groupby(['source', 'target']).size().reset_index(name='value')
        
        # Create node lists and map source/target to indices
        source_nodes = [f"{source_name} {i}" for i in np.unique(source_labels)]
        target_nodes = [f"{target_name} {i}" for i in np.unique(target_labels)]
        
        nodes = source_nodes + target_nodes
        
        # Map source and target to node indices
        source_map = {val: i for i, val in enumerate(np.unique(source_labels))}
        target_map = {val: i + len(source_map) for i, val in enumerate(np.unique(target_labels))}
        
        # Create source and target indices
        sources = [source_map[s] for s in flow_counts['source']]
        targets = [target_map[t] for t in flow_counts['target']]
        
        return nodes, sources, targets, flow_counts['value']
    
    # Create Sankey data for each model
    dgi_nodes, dgi_sources, dgi_targets, dgi_values = create_sankey_data(
        ground_truth_labels, dgi_assign, "GT", "DGI")
    
    glattcd_nodes, glattcd_sources, glattcd_targets, glattcd_values = create_sankey_data(
        ground_truth_labels, glattcd_assign, "GT", "GLAttCD")
    
    enhanced_nodes, enhanced_sources, enhanced_targets, enhanced_values = create_sankey_data(
        ground_truth_labels, enhanced_assign, "GT", "Enhanced")
    
    # Create a subplot figure for the three Sankey diagrams
    fig = make_subplots(rows=3, cols=1, 
                        subplot_titles=("DGI Community Alignment", 
                                        "GLAttCD Community Alignment", 
                                        "Enhanced GLAttCD Community Alignment"),
                        vertical_spacing=0.1,
                        specs=[[{"type": "sankey"}], 
                               [{"type": "sankey"}], 
                               [{"type": "sankey"}]])
    
    # Add DGI Sankey
    fig.add_trace(
        go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=dgi_nodes
            ),
            link=dict(
                source=dgi_sources,
                target=dgi_targets,
                value=dgi_values
            )
        ),
        row=1, col=1
    )
    
    # Add GLAttCD Sankey
    fig.add_trace(
        go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=glattcd_nodes
            ),
            link=dict(
                source=glattcd_sources,
                target=glattcd_targets,
                value=glattcd_values
            )
        ),
        row=2, col=1
    )
    
    # Add Enhanced GLAttCD Sankey
    fig.add_trace(
        go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=enhanced_nodes
            ),
            link=dict(
                source=enhanced_sources,
                target=enhanced_targets,
                value=enhanced_values
            )
        ),
        row=3, col=1
    )
    
    fig.update_layout(
        height=1500,
        width=1000,
        title_text="Community Alignment with Ground Truth"
    )
    
    sankey_path = os.path.join(args.output_dir, "sankey_diagrams.html")
    fig.write_html(sankey_path)
    print(f'Saved the Sankey diagrams to {sankey_path}', file=sys.stderr)

except ImportError:
    print("Plotly not installed. Skipping Sankey diagram visualization.")