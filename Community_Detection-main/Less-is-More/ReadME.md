# LessIsMore: Graph Community Detection

This repository implements the "LessIsMore" approach for community detection in graph-structured data using Deep Graph Infomax (DGI) combined with modularity optimization.

## Overview

LessIsMore is a deep learning approach to graph community detection that:
- Learns meaningful node embeddings using Deep Graph Infomax
- Utilizes Louvain algorithm to identify initial structural communities
- Refines community assignments through modularity optimization
- Produces high-quality community partitions that match ground truth well

## Training the Model

To train the models, run one of the following commands, per choice:

```bash
python main.py --model dgi --train_iters 401
```

```bash
python main.py --model enhanced --use_louvain --mod_weight 1.0 --ce_weight 0.5 --dbi_weight 0.1 --train_iters 1001
```

```bash
python main.py --model enhanced --mod_weight 1.0 --ce_weight 0.7 --dbi_weight 0.2 --train_iters 1001
```


### Command Line Arguments

| Argument | Description | Type | Default |
|----------|-------------|------|---------|
| `--model` | Model to use(dgi or glattcd) | string | dgi |
| `--dataset` | Dataset to use (e.g., cora, citeseer, pubmed) | string | cora |
| `--lr` | Learning rate for the optimizer | float | 0.001 |
| `--hidden` | Number of hidden units in the encoder | int | 512 |
| `--K` | Initial number of communities/partitions | int | 7 |
| `--clustertemp` | Temperature parameter for softmax in cluster assignments (higher = harder assignments) | float | 30 |
| `--train_iters` | Maximum number of training iterations | int | 1001 |
| `--seed` | Random seed for reproducibility | int | 24 |

**Note**: The `--K` parameter is automatically overridden by the number of significant communities detected by the Louvain algorithm.

**Model**: The best model is stored in the model.pkl file in the same directory. The `visualise.py` script loads the same file for extracting the community assignment information

## Visualization...

After training, you can visualize the detected communities by running:

```bash
python visualize_compare.py --use_louvain
```

The model flag can have one of 2 options(dgi or glattcd)

This will generate a 2D visualization of the node embeddings colored by community assignment.

## Comparison between DGI and GLAttCD

| Aspect               | DGI                                         | GLAttCD                                           | Similarity/Difference                                                |
|----------------------|----------------------------------------------|---------------------------------------------------|----------------------------------------------------------------------|
| Initial Communities  | Louvain algorithm                            | Louvain algorithm                                 | Similar: Both use the same algorithm for initialization             |
| Base Architecture    | GCN encoder                                  | Dual GCN encoders with attention                  | Different: GLAttCD adds a global view and attention mechanism       |
| Node Representation  | Single-view local embeddings                 | Fused local-global embeddings                     | Different: GLAttCD creates more comprehensive embeddings            |
| Training Objective   | Mutual information + modularity              | Modularity directly                               | Different: DGI includes additional MI objective                     |
| Global Information   | Indirect through graph summary               | Explicit through global pooling                   | Different: GLAttCD has dedicated global representation              |
| Information Fusion   | None                                         | Cross-view attention mechanism                    | Different: GLAttCD selectively incorporates global context          |
| Community Assignment | Similarity to community centers              | Similarity to community centers                   | Similar: Both use distance-based assignment                         |
| Loss Weighting       | Scaled modularity (0.001)                    | Direct modularity                                 | Different: GLAttCD optimizes modularity directly                    |
| Cluster Separation   | DBI: 0.476                                   | DBI: 0.251                                        | Different: GLAttCD produces better separated clusters               |
| Community Count      | Detects 7 communities (vs. 6 ground truth)   | Detects 6 communities (matches ground truth)      | Different: GLAttCD better identifies true community count           |
| Computational Cost   | Lower (68.6s)                                | Higher (402.6s)                                   | Different: GLAttCD requires more computation                        |

## Repository Structure

- `main.py`: Main training script
- `DGI.py`: Deep Graph Infomax implementation
- `GLAttCD.py`: Global-Local-Atention for Community Detection Implementation
- `model.py`: Neural network components (encoder, summarizer, etc.)
- `evaluation.py`: Metrics for community detection evaluation
- `visualise.py`: Community visualization tool
- `utils/load_data.py`: Data loading utilities

# Community Detection Model Comparison

## Model Results Comparison

| Metric | DGI Model | Our Model |
|--------|-----------|------------------------------|
| Min DBI | 0.4763 | 0.3633 |
| Max Q | 0.7656 | 0.7577 |
| Max NMI | 0.5668 | 0.6393 |
| Max ACC | 0.6824 | 0.7419 |
| Max F1 | 0.6621 | 0.7125 |
| Max ARI | 0.4980 | 0.5720 |
| Running Time (s) | 68.56 | 259.07 |

## Performance Improvement

| Metric | Improvement (Our Model vs DGI) |
|--------|------------------------------|
| Min DBI | -23.7% (lower is better) |
| Max Q | -1.0% |
| Max NMI | +12.8% |
| Max ACC | +8.7% |
| Max F1 | +7.6% |
| Max ARI | +14.9% |
| Running Time | +277.9% (slower) |

## Model Parameters

### DGI Model
- Dataset: Cora
- Selected Structural Communities: 9151, 80, 325, 443, 523, 155, 536, 88, 96
- Loss Parameters: 0.0_0.001_0.0
- Tested Epoch: 119th

### Enhanced GLAttCD with Louvain
- Dataset: Cora
- Selected Structural Communities: 9151, 80, 325, 443, 523, 155, 536, 88, 96
- Model Parameters:
  - Use Louvain: True
  - Modularity Weight: 1.0
  - CE Weight: 0.5
  - DBI Weight: 0.1
- Tested Epoch: 951th