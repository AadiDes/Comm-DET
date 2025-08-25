from model import Encoder, corruption, Summarizer, cluster_net
from utils.load_data import load_data
from tqdm import tqdm
from DGI import DeepGraphInfomax
from GLAttCD import GLAttCD, EnhancedGLAttCD
import evaluation
import time
import numpy as np
import argparse
import torch
import os
import networkx as nx
from sklearn.metrics import davies_bouldin_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, choices=['dgi', 'glattcd', 'enhanced'], default='enhanced',
                   help='Model to use')
parser.add_argument('--lr', type=float, default=0.001,
                    help='learning rate.')
parser.add_argument('--hidden', type=int, default=512,
                    help='Number of hidden units.')
parser.add_argument('--dataset', type=str, default="cora",
                    help='which network to load')
parser.add_argument('--K', type=int, default=7,
                    help='How many partitions')
parser.add_argument('--clustertemp', type=float, default=20,
                    help='how hard to make the softmax for the cluster assignments')
parser.add_argument('--train_iters', type=int, default=1001,
                    help='number of training iterations')
parser.add_argument('--seed', type=int, default=24, 
                    help='Random seed.')
parser.add_argument('--use_louvain', action='store_true',
                    help='Whether to use Louvain communities for initialization')
parser.add_argument('--mod_weight', type=float, default=1.0,
                    help='Weight for modularity loss')
parser.add_argument('--ce_weight', type=float, default=0.5,
                    help='Weight for cross-entropy loss')
parser.add_argument('--dbi_weight', type=float, default=0.1,
                    help='Weight for DBI loss')
parser.add_argument('--eval_interval', type=int, default=2,
                    help='Evaluation interval during training')
parser.add_argument('--patience', type=int, default=200,
                    help='Early stopping patience')
parser.add_argument('--plot_losses', action='store_true', default=True,
                    help='Whether to plot losses during training')


args = parser.parse_args()


def make_modularity_matrix(adj):
    device = adj.device
    adj = adj * (torch.ones(adj.shape[0], adj.shape[0], device=device) - torch.eye(adj.shape[0], device=device))
    degrees = adj.sum(dim=0).unsqueeze(1)
    mod = adj - degrees @ degrees.t() / adj.sum()
    return mod


def count(label):
    cnt = [0] * 20
    for i in label:
        cnt[i] += 1
    print(cnt)


def result(graph, pred, labels):
    pred_np = pred.numpy()
    nmi = evaluation.NMI_helper(pred_np, labels)
    ac = evaluation.matched_ac(pred_np, labels)
    f1 = evaluation.cal_F_score(pred_np, labels)[0]
    ari = evaluation.adjusted_rand_score(pred_np, labels)
    q = evaluation.compute_modularity(graph, pred)
    return nmi, ac, f1, ari, q


def train_dgi_or_glattcd():
    model.train()
    optimizer.zero_grad()
    pos_z, mu, r, dist = model(feat, edge, selected_communities)
    modularity_loss = model.modularity(mu, r, pos_z, dist, adj, test_object, args)
    if args.model == 'dgi':
        loss = 0.001 * modularity_loss
    else:
        loss = modularity_loss
    loss.backward()
    optimizer.step()
    return loss.item(), modularity_loss.item(), None, None


def train_enhanced():
    model.train()
    optimizer.zero_grad()
    
    use_louvain = args.use_louvain if hasattr(args, 'use_louvain') else True
    communities = selected_communities if use_louvain else None
    
    pos_z, mu, r, dist, logits = model(feat, edge, communities, use_louvain)
    
    combined_loss, mod_loss, ce_loss, dbi_loss = model.combined_loss(
        pos_z, mu, r, dist, adj, test_object, label, logits, args)
    
    loss = combined_loss
    loss.backward()
    optimizer.step()
    
    return loss.item(), mod_loss.item(), ce_loss.item(), dbi_loss.item()


def test(model):
    model.eval()

    with torch.no_grad():
        if args.model == 'enhanced':
            use_louvain = args.use_louvain if hasattr(args, 'use_louvain') else True
            communities = selected_communities if use_louvain else None
            node_emb, mu, r, _, _ = model(feat, edge, communities, use_louvain)
        else:
            node_emb, mu, r, _ = model(feat, edge, selected_communities)

    r_assign = r.argmax(dim=1)
    print('label is:')
    count(label)
    print('result of r_assign is:')
    count(r_assign)
    
    ground_truth_communities = len(set(list(label.cpu().numpy() if torch.is_tensor(label) else label))) - (0 in label.cpu().numpy() if torch.is_tensor(label) else label)
    detected_communities = []
    for t in r_assign:
        detected_communities.append(t.item())
        
    detected_communities = len(set(detected_communities)) - (0 in detected_communities)
    
    print(f"Ground Truth Communities: {ground_truth_communities}")
    print(f"Detected Communities: {detected_communities}")
    
    r_nmi, r_ac, r_f1, r_ari, q = result(graph, r_assign.cpu(), label.cpu() if torch.is_tensor(label) else label)
    DBI = davies_bouldin_score(node_emb.cpu().numpy(), r_assign.cpu().numpy())
    print("New Center Metrics: ", r_nmi, r_ac, r_f1, r_ari, DBI, q)
    return node_emb, r_assign, r_nmi, r_ac, r_f1, r_ari, DBI, q


def plot_training_losses(losses, mod_losses, ce_losses, dbi_losses, model_type):
    """Plot training losses over epochs"""
    os.makedirs('figures', exist_ok=True)
    
    epochs = range(1, len(losses) + 1)
    
    plt.figure(figsize=(12, 8))
    
    # Total loss
    plt.subplot(2, 2, 1)
    plt.plot(epochs, losses, 'b-', label='Total Loss')
    plt.title('Total Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # Modularity loss
    plt.subplot(2, 2, 2)
    plt.plot(epochs, mod_losses, 'r-', label='Modularity Loss')
    plt.title('Modularity Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    
    if model_type == 'enhanced':
        # Cross-entropy loss
        plt.subplot(2, 2, 3)
        plt.plot(epochs, ce_losses, 'g-', label='Cross-Entropy Loss')
        plt.title('Cross-Entropy Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(True)
        
        # DBI loss
        plt.subplot(2, 2, 4)
        plt.plot(epochs, dbi_losses, 'm-', label='DBI Loss')
        plt.title('DBI Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'figures/{model_type}_losses.png')
    print(f"Loss plots saved to figures/{model_type}_losses.png")
    plt.close()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)

os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

if args.model == 'dgi':
    file_name = "results/result_dgi.csv"
elif args.model == 'glattcd':
    file_name = "results/result_glattcd.csv"
else:
    if args.use_louvain:
        file_name = "results/result_enhanced_louvain.csv"
    else:
        file_name = "results/result_enhanced_no_louvain.csv"

start_time = time.perf_counter()

with open(file_name, "a+") as file:
    print("****************************", args.dataset, "dataset ******************************", file=file)
    print("****************************", args.model, "model ******************************", file=file)
    if args.model == 'enhanced':
        print(f"Use Louvain: {args.use_louvain}, Mod weight: {args.mod_weight}, CE weight: {args.ce_weight}, DBI weight: {args.dbi_weight}", file=file)

data = load_data("./", args.dataset, "tensor", "npy", "npy", False, False, False, None)
feat = data.feature.type(torch.float32).to(device)
label = data.label.to(device) if torch.is_tensor(data.label) else torch.tensor(data.label).to(device)

A = data.adj
adj = torch.tensor(A, dtype=torch.float32).to(device)
indices = np.where(A == 1)
indices_array = np.array(indices)
edge = torch.tensor(indices_array).to(device)

test_object = make_modularity_matrix(adj)

num_features = feat.shape[1]

num_classes = len(set(data.label.tolist() if torch.is_tensor(data.label) else data.label.tolist()))

graph = nx.from_numpy_array(A)
structure_community = nx.community.louvain_communities(graph, resolution=0.3, threshold=1e-09, seed=123)

# Filter communities based on size
structure_community_node_number = [len(i) for i in structure_community]
mean_size = np.mean(structure_community_node_number)
std_deviation = np.std(structure_community_node_number)
threshold = mean_size + 0.5*std_deviation
selected_communities = [community for community in structure_community if len(community) > threshold]

K = len(selected_communities) if selected_communities else num_classes
args.K = K

# Log community information
with open(file_name, "a+") as file:
    print(f"The Number of Selected Structural Communities: {K}", end='', file=file)
    if selected_communities:
        print(*[len(i) for i in selected_communities], sep=' ', file=file)
    else:
        print(" (No Louvain communities selected)", file=file)

# Set up model
hidden_size = args.hidden

if args.model == 'dgi':
    model = DeepGraphInfomax(
        hidden_channels=hidden_size,
        encoder=Encoder(num_features, hidden_size),
        summary=Summarizer(),
        corruption=corruption,
        args=args,
        cluster=cluster_net
    ).to(device)
elif args.model == 'glattcd':
    model = GLAttCD(
        feature_dim=num_features,
        hidden_dim=hidden_size,
        args=args
    ).to(device)
else:  # enhanced
    model = EnhancedGLAttCD(
        feature_dim=num_features,
        hidden_dim=hidden_size,
        num_classes=num_classes,
        args=args
    ).to(device)

# Set optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-3)

# Initialize metrics tracking
max_nmi = 0
max_ac = 0
max_ari = 0
max_f1 = 0
min_dbi = 3
max_q = 0

# Lists to store loss values for plotting
all_losses = []
all_mod_losses = []
all_ce_losses = []
all_dbi_losses = []

# Begin training
with open(file_name, "a+") as file:
    print(f"Start training with model {args.model}!!!=================================", file=file)

stop_cnt = 0
best_idx = 0
min_loss = 1e9
real_epoch = 0

# Main training loop
for epoch in tqdm(range(1, args.train_iters), desc='Training Loop...'):
    if args.model == 'enhanced':
        loss, mod_loss, ce_loss, dbi_loss = train_enhanced()
        # Store loss values for plotting
        all_losses.append(loss)
        all_mod_losses.append(mod_loss)
        all_ce_losses.append(ce_loss)
        all_dbi_losses.append(dbi_loss)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Loss={loss:.4f}, Mod={mod_loss:.4f}, CE={ce_loss:.4f}, DBI={dbi_loss:.4f}")
    else:
        loss, mod_loss, _, _ = train_dgi_or_glattcd()
        # Store loss values for plotting
        all_losses.append(loss)
        all_mod_losses.append(mod_loss)
    
    if epoch % args.eval_interval == 0 and epoch > 0:
        final_z, final_r, tmp_max_nmi, tmp_max_ac, tmp_max_f1, tmp_max_ari, tmp_max_dbi, tmp_max_q = test(model)

        max_nmi = max(max_nmi, tmp_max_nmi)
        max_ac = max(max_ac, tmp_max_ac)
        max_f1 = max(max_f1, tmp_max_f1)
        max_ari = max(max_ari, tmp_max_ari)
        min_dbi = min(min_dbi, tmp_max_dbi)
        max_q = max(max_q, tmp_max_q)
    
    # Save best model and check for early stopping
    if loss < min_loss:
        min_loss = loss
        best_idx = epoch
        stop_cnt = 0
        torch.save(model.state_dict(), f'models/{args.model.lower()}{"_no_louvain" if args.model == "enhanced" and not args.use_louvain else ""}.pkl')
    else:
        stop_cnt += 1
    
    if stop_cnt >= args.patience:
        real_epoch = epoch
        break

# Plot losses if enabled
if args.plot_losses:
    plot_training_losses(all_losses, all_mod_losses, all_ce_losses if args.model == 'enhanced' else None, 
                        all_dbi_losses if args.model == 'enhanced' else None, args.model)

# Final evaluation
with open(file_name, "a+") as file:
    print(f'Loading {best_idx}th epoch for testing', file=file)

model_path = f'models/{args.model.lower()}{"_no_louvain" if args.model == "enhanced" and not args.use_louvain else ""}.pkl'
model.load_state_dict(torch.load(model_path))

with open(file_name, "a+") as file:
    print('Start testing !!!', file=file)

test(model)
print("max nmi", max_nmi)
print("max ac:", max_ac)
print("max f1:", max_f1)
print("max ari:", max_ari)
print("min dbi", min_dbi)
print("max q:", max_q)

# Log final results
with open(file_name, "a+") as file:
    if args.model == 'enhanced':
        if args.use_louvain:
            print(f"The result of Enhanced GLAttCD with Louvain:-----------------", file=file)
        else:
            print(f"The result of Enhanced GLAttCD without Louvain:-----------------", file=file)
    elif args.model == 'dgi':
        print(f"The result of DGI model:-----------------", file=file)
    else:
        print(f"The result of GLAttCD model:-----------------", file=file)
        
    print("\tmin DBI:", min_dbi,
          "\n\tmax Q:", max_q,
          "\n\tmax NMI:", max_nmi,
          "\n\tmax ACC:", max_ac,
          "\n\tmax F1:", max_f1,
          "\n\tmax ARI:", max_ari,
          file=file)

end_time = time.perf_counter()
running_time = end_time - start_time
with open(file_name, "a+") as file:
    print(f"The running time:{running_time}s", file=file)