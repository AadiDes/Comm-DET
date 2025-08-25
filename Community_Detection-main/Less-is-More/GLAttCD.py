import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from sklearn.metrics.pairwise import euclidean_distances
import numpy as np

EPS = 1e-15

class LocalEncoder(nn.Module):
    """Local view encoder that captures node-level neighborhood information"""
    def __init__(self, in_channels, hidden_channels):
        super(LocalEncoder, self).__init__()
        # Using GCN for local neighborhood encoding
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.prelu = nn.PReLU(hidden_channels)
        
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.prelu(x)
        x = self.conv2(x, edge_index)
        x = self.prelu(x)
        return x

class GlobalEncoder(nn.Module):
    """Global view encoder that captures graph-level structural patterns"""
    def __init__(self, in_channels, hidden_channels):
        super(GlobalEncoder, self).__init__()
        # Using diffusion-based approach for global view
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.prelu = nn.PReLU(hidden_channels)
        
    def forward(self, x, edge_index, batch=None):
        x = self.conv1(x, edge_index)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.prelu(x)
        x = self.conv2(x, edge_index)
        x = self.prelu(x)
        
        # Create global representation by pooling
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        global_repr = global_mean_pool(x, batch)
        
        # Expand global representation to match node count
        expanded_global = global_repr[batch]
        
        return expanded_global

class CrossViewAttention(nn.Module):
    """Attention mechanism between local and global views"""
    def __init__(self, hidden_channels):
        super(CrossViewAttention, self).__init__()
        self.hidden_channels = hidden_channels
        
        # Attention mechanism
        self.query_transform = nn.Linear(hidden_channels, hidden_channels)
        self.key_transform = nn.Linear(hidden_channels, hidden_channels)
        self.value_transform_local = nn.Linear(hidden_channels, hidden_channels)
        self.value_transform_global = nn.Linear(hidden_channels, hidden_channels)
        
        # Output projection
        self.output_transform = nn.Linear(hidden_channels, hidden_channels)
        
    def forward(self, local_repr, global_repr):
        # Transform inputs
        queries = self.query_transform(local_repr)
        keys = self.key_transform(global_repr)
        values_local = self.value_transform_local(local_repr)
        values_global = self.value_transform_global(global_repr)
        
        # Compute attention scores
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1)) / (self.hidden_channels ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention
        attended_values = torch.matmul(attention_weights, values_global)
        
        # Combine with local values (residual connection)
        combined = values_local + attended_values
        
        # Final projection
        output = self.output_transform(combined)
        
        return output

class GLAttCD(nn.Module):
    """
    Global-Local Attention Community Detection model.
    Uses attention between global and local views to detect communities.
    """
    def __init__(self, feature_dim, hidden_dim, args):
        super(GLAttCD, self).__init__()
        self.hidden_dim = hidden_dim
        
        # Local and global encoders
        self.local_encoder = LocalEncoder(feature_dim, hidden_dim)
        self.global_encoder = GlobalEncoder(feature_dim, hidden_dim)
        
        # Cross-view attention
        self.cross_attention = CrossViewAttention(hidden_dim)
        
        # Community assignment layer
        self.community_layer = nn.Linear(hidden_dim, hidden_dim)
        
        # Parameters for community detection
        self.K = args.K
        self.cluster_temp = args.clustertemp
        self.weight = Parameter(torch.Tensor(hidden_dim, hidden_dim))
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, x, edge_index, selected_communities):
        local_repr = self.local_encoder(x, edge_index)
        
        global_repr = self.global_encoder(x, edge_index)
        
        fused_repr = self.cross_attention(local_repr, global_repr)
        
        pos_z = F.normalize(fused_repr, p=2, dim=1)
        
        # community_tensors = [torch.tensor(list(comm), dtype=torch.long) for comm in selected_communities]
        if selected_communities is None:
            if not hasattr(self, 'centers'):
                self.centers = nn.Parameter(torch.randn(self.K, self.hidden_dim))
                nn.init.xavier_uniform_(self.centers)
            mu = self.centers
        else:
            device = pos_z.device
            community_tensors = [torch.tensor(list(comm), dtype=torch.long, device=device) for comm in selected_communities]
            centers = [torch.mean(pos_z.index_select(0, comm_tensor), dim=0) for comm_tensor in community_tensors]
            mu = torch.stack(centers, dim=0)
        
        # centers = [torch.mean(pos_z.index_select(0, comm_tensor), dim=0) for comm_tensor in community_tensors]
        # mu = torch.stack(centers, dim=0)
        
        dist = pos_z @ mu.t()
        
        r = torch.softmax(self.cluster_temp * dist, 1)
        
        return pos_z, mu, r, dist
    
    def modularity(self, mu, r, embeds, dist, bin_adj, mod, args):
        """Calculate modularity loss"""
        device = bin_adj.device
        bin_adj_nodiag = bin_adj.clone()
        bin_adj_nodiag.fill_diagonal_(0)
        adj_sum = bin_adj_nodiag.sum()
        if adj_sum == 0:
            return 0
        loss = (1. / adj_sum) * (r.t() @ mod @ r).trace()
        return -loss
    
class EnhancedGLAttCD(GLAttCD):
    """
    Enhanced Global-Local Attention Community Detection model.
    Extends the original GLAttCD with classification capabilities and
    optional learnable community centers.
    """
    def __init__(self, feature_dim, hidden_dim, num_classes, args):
        super(EnhancedGLAttCD, self).__init__(feature_dim, hidden_dim, args)
        self.num_classes = num_classes
        
        # Add a classification head
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
        # Add learnable community centers for initialization without Louvain
        self.learnable_centers = Parameter(torch.Tensor(args.K, hidden_dim))
        self.reset_learnable_parameters()
        
        # Loss weights
        self.mod_weight = args.mod_weight
        self.ce_weight = args.ce_weight
        self.dbi_weight = args.dbi_weight
        
    def reset_learnable_parameters(self):
        nn.init.xavier_uniform_(self.learnable_centers)
        
    def forward(self, x, edge_index, selected_communities=None, use_louvain=True):
        # Get local and global representations
        local_repr = self.local_encoder(x, edge_index)
        global_repr = self.global_encoder(x, edge_index)
        
        # Apply cross-view attention
        fused_repr = self.cross_attention(local_repr, global_repr)
        
        # Normalize embeddings
        pos_z = F.normalize(fused_repr, p=2, dim=1)
        
        # Classification logits - used for supervised loss
        classification_logits = self.classifier(pos_z)
        
        # Community centers (with or without Louvain)
        if not use_louvain or selected_communities is None:
            # Use learnable centers
            mu = self.learnable_centers
        else:
            # Use Louvain communities
            device = pos_z.device
            community_tensors = [torch.tensor(list(comm), dtype=torch.long, device=device) for comm in selected_communities]
            centers = [torch.mean(pos_z.index_select(0, comm_tensor), dim=0) for comm_tensor in community_tensors]
            mu = torch.stack(centers, dim=0)
        
        # Calculate distances and soft assignments
        dist = pos_z @ mu.t()
        r = torch.softmax(self.cluster_temp * dist, 1)
        
        return pos_z, mu, r, dist, classification_logits
    
    def classification_loss(self, logits, labels):
        """Cross-entropy loss for node classification"""
        return F.cross_entropy(logits, labels)
    
    def estimate_dbi_loss(self, embeddings, r):
        """Estimate Davies-Bouldin Index as a differentiable loss
        This is an approximation since the actual DBI is not directly differentiable
        """
        assignments = r.argmax(dim=1)
        unique_clusters = torch.unique(assignments)
        n_clusters = len(unique_clusters)
        
        if n_clusters <= 1:
            return torch.tensor(0.0, device=embeddings.device)
        
        # Calculate cluster centers
        centers = []
        for i in unique_clusters:
            cluster_mask = (assignments == i)
            if cluster_mask.sum() > 0:
                center = embeddings[cluster_mask].mean(dim=0)
                centers.append(center)
        
        centers = torch.stack(centers)
        
        # Calculate average distance of points to their cluster center
        cluster_avg_distances = []
        for i, center in zip(unique_clusters, centers):
            cluster_mask = (assignments == i)
            if cluster_mask.sum() > 0:
                cluster_points = embeddings[cluster_mask]
                distances = torch.norm(cluster_points - center.unsqueeze(0), dim=1)
                avg_distance = distances.mean()
                cluster_avg_distances.append(avg_distance)
        
        if not cluster_avg_distances:
            return torch.tensor(0.0, device=embeddings.device)
            
        cluster_avg_distances = torch.stack(cluster_avg_distances)
        
        # Calculate center-to-center distances
        center_distances = torch.cdist(centers, centers, p=2)
        center_distances = center_distances + torch.eye(n_clusters, device=center_distances.device) * 1e6  # Mask diagonal
        
        # For each cluster, find the worst ratio with another cluster
        ratios = []
        for i in range(n_clusters):
            si = cluster_avg_distances[i]
            other_distances = center_distances[i]
            other_clusters = torch.arange(n_clusters, device=other_distances.device) != i
            if other_clusters.sum() > 0:
                min_distance = other_distances[other_clusters].min()
                if min_distance > 0:  # Avoid division by zero
                    ratio = (si + cluster_avg_distances) / min_distance
                    ratios.append(ratio.max())
        
        if not ratios:
            return torch.tensor(0.0, device=embeddings.device)
            
        # DBI is the average of the worst ratios
        dbi_estimate = torch.stack(ratios).mean()
        return dbi_estimate
    
    def combined_loss(self, pos_z, mu, r, dist, adj, mod_matrix, labels, logits, args):
        """
        Combined loss function with modularity, classification, and DBI components
        """
        # Modularity loss (structural quality)
        modularity_loss = self.modularity(mu, r, pos_z, dist, adj, mod_matrix, args)
        
        # Classification loss (label alignment)
        ce_loss = self.classification_loss(logits, labels)
        
        # DBI approximation loss (cluster separation)
        dbi_loss = self.estimate_dbi_loss(pos_z, r)
        
        # Combined weighted loss
        combined = (self.mod_weight * modularity_loss + 
                   self.ce_weight * ce_loss + 
                   self.dbi_weight * dbi_loss)
        
        return combined, modularity_loss, ce_loss, dbi_loss