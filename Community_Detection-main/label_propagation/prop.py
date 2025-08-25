import networkx as nx
import os
import imageio
import argparse
import matplotlib.pyplot as plt
import random
from collections import Counter

def label_propagation_communities(G):
    labels = {node: node for node in G.nodes()}
    step = 0
    pos = nx.spring_layout(G, seed=42)

    draw_graph(G, labels, f"lp_{step}", pos)
    step += 1

    while True:
        nodes = list(G.nodes())
        random.shuffle(nodes)
        updated = False

        for node in nodes:
            neighbor_labels = [labels[neighbor] for neighbor in G.neighbors(node)]
            if neighbor_labels:
                most_common_label = Counter(neighbor_labels).most_common(1)[0][0]
                if labels[node] != most_common_label:
                    labels[node] = most_common_label
                    updated = True

        draw_graph(G, labels, f"lp_{step}", pos)
        print(f"Saved step: lp_{step}.png")
        step += 1

        if not updated:
            break

    communities = {}
    for node, label in labels.items():
        communities.setdefault(label, []).append(node)

    create_gif(step)

    return communities, labels, step


def draw_graph(graph, labels, filename, pos):
    unique_labels = set(labels.values())
    color_map = {label: f"C{i}" for i, label in enumerate(unique_labels)}
    node_colors = [color_map[labels[node]] for node in graph.nodes()]

    plt.figure(figsize=(8, 6))
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_color=node_colors,
        node_size=500,
        font_size=10,
        edge_color="gray",
    )

    os.makedirs("imgs", exist_ok=True)
    plt.savefig(os.path.join("imgs", f"{filename}.png"))
    plt.close()


def create_gif(steps, duration=2000):
    filenames = [f"imgs/lp_{i}.png" for i in range(steps)]

    images = [imageio.imread(filename) for filename in filenames]

    imageio.mimsave("lp.gif", images, duration=duration)


def graph_options(args):
    edges_options = {
        "plain": [
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("b", "d"),
            ("c", "d"),
            ("d", "e"),
            ("e", "a"),
            ("e", "b"),
        ],
        "star": [
            ("a", "b"),
            ("a", "c"),
            ("a", "d"),
            ("a", "e"),
            ("a", "f"),
        ],
        "cycle": [
            ("a", "b"),
            ("b", "c"),
            ("c", "d"),
            ("d", "e"),
            ("e", "a"),
        ],
        "ex_comm": [
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("a", "d"),
            ("b", "d"),
            ("c", "d"),
            ("e", "f"),
            ("e", "g"),
            ("f", "g"),
            ("e", "h"),
            ("f", "h"),
            ("g", "h"),
            ("c", "e"),
            ("d", "f"),
        ],
        "varied_comm": [
            ("a", "b"),
            ("a", "c"),
            ("a", "d"),
            ("a", "e"),
            ("b", "c"),
            ("b", "d"),
            ("b", "e"),
            ("c", "d"),
            ("c", "e"),
            ("d", "e"),
            ("f", "g"),
            ("f", "h"),
            ("g", "h"),
            ("i", "j"),
            ("i", "k"),
            ("i", "l"),
            ("j", "k"),
            ("j", "l"),
            ("m", "n"),
            ("e", "f"),
            ("h", "i"),
            ("l", "m"),
        ],
    }

    if args.graph in edges_options:
        G = nx.Graph()
        G.add_edges_from(edges_options[args.graph])
    elif args.graph == "erdos_renyi":
        G = nx.erdos_renyi_graph(n=args.erdos_renyi_vertices, p=0.2)
    elif args.graph == "barabasi_albert_graph":
        G = nx.barabasi_albert_graph(n=20, m=2)
    elif args.graph == "planted_partition_graph":
        G = nx.planted_partition_graph(l=2, k=10, p_in=0.5, p_out=0.1)
    elif args.graph == "random_regular":
        G = nx.random_regular_graph(d=3, n=20)
    elif args.graph == "complete":
        G = nx.complete_graph(n=20)
    elif args.graph == 'karate':
        G = nx.karate_club_graph()
    elif args.graph == 'bipartite':
        G = nx.complete_bipartite_graph(3, 2)
    else:
        raise ValueError(f"Unsupported graph type: {args.graph}")

    og_labels = {node: node for node in G.nodes()}
    draw_graph(G, og_labels, "og", nx.spring_layout(G, seed=42))

    communities, labels, steps = label_propagation_communities(G)
    draw_graph(G, labels, "lp", nx.spring_layout(G, seed=42))
    num_edges = G.number_of_edges()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label propagation algorithm")
    parser.add_argument(
        "--graph",
        type=str,
        default="karate",
        help="Graph type to use. Options: plain, star, cycle, erdos_renyi, barabasi_albert_graph, planted_partition_graph, random_regular, complete, ex_comm, varied_comm, karate, bipartite",
    )
    parser.add_argument(
        '--erdos_renyi_vertices',
        type=int,
        default=20,
        help='Number of vertices for Erdos Renyi graph'
    )
    args = parser.parse_args()
    graph_options(args)
