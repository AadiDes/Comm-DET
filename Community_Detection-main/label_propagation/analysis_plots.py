import matplotlib.pyplot as plt
import numpy as np

output_values_1 = """
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 6
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 7
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 9
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 7
Vertices: 20: Steps: 6
Vertices: 20: Steps: 6
Vertices: 20: Steps: 8
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 3
Vertices: 20: Steps: 5
Vertices: 20: Steps: 7
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 7
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 10
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 7
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 6
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 5
Vertices: 20: Steps: 9
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 5
Vertices: 20: Steps: 5
Vertices: 20: Steps: 5
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 4
Vertices: 20: Steps: 7
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 4
Vertices: 20: Steps: 6
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
Vertices: 20: Steps: 5
Vertices: 20: Steps: 4
"""

steps = [int(line.split(":")[-1]) for line in output_values_1.strip().split("\n")]

plt.figure(figsize=(8, 5))
plt.hist(steps, bins=np.arange(min(steps)-0.5, max(steps)+1.5, 1), edgecolor='black', alpha=0.75)
plt.xlabel("Number of Steps")
plt.ylabel("Frequency")
plt.title("Distribution of Algorithm Termination Steps")
plt.xticks(range(min(steps), max(steps) + 1))
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('steps_distribution.png')

output_values_2 = """
Number of Vertices: 10: Number of Steps: 3
Number of Vertices: 12: Number of Steps: 4
Number of Vertices: 14: Number of Steps: 3
Number of Vertices: 16: Number of Steps: 4
Number of Vertices: 18: Number of Steps: 6
Number of Vertices: 20: Number of Steps: 5
Number of Vertices: 22: Number of Steps: 4
Number of Vertices: 24: Number of Steps: 7
Number of Vertices: 26: Number of Steps: 5
Number of Vertices: 28: Number of Steps: 5
Number of Vertices: 30: Number of Steps: 7
Number of Vertices: 32: Number of Steps: 4
Number of Vertices: 34: Number of Steps: 5
Number of Vertices: 36: Number of Steps: 5
Number of Vertices: 38: Number of Steps: 5
Number of Vertices: 40: Number of Steps: 5
Number of Vertices: 42: Number of Steps: 7
Number of Vertices: 44: Number of Steps: 5
Number of Vertices: 46: Number of Steps: 4
Number of Vertices: 48: Number of Steps: 5
Number of Vertices: 50: Number of Steps: 5
Number of Vertices: 52: Number of Steps: 5
Number of Vertices: 54: Number of Steps: 4
Number of Vertices: 56: Number of Steps: 5
Number of Vertices: 58: Number of Steps: 4
Number of Vertices: 60: Number of Steps: 5
Number of Vertices: 62: Number of Steps: 5
Number of Vertices: 64: Number of Steps: 5
Number of Vertices: 66: Number of Steps: 5
Number of Vertices: 68: Number of Steps: 6
Number of Vertices: 70: Number of Steps: 6
Number of Vertices: 72: Number of Steps: 4
Number of Vertices: 74: Number of Steps: 4
Number of Vertices: 76: Number of Steps: 4
Number of Vertices: 78: Number of Steps: 5
Number of Vertices: 80: Number of Steps: 4
Number of Vertices: 82: Number of Steps: 4
Number of Vertices: 84: Number of Steps: 4
Number of Vertices: 86: Number of Steps: 4
Number of Vertices: 88: Number of Steps: 4
Number of Vertices: 90: Number of Steps: 5
Number of Vertices: 92: Number of Steps: 5
Number of Vertices: 94: Number of Steps: 4
Number of Vertices: 96: Number of Steps: 4
Number of Vertices: 98: Number of Steps: 5
Number of Vertices: 100: Number of Steps: 4
Number of Vertices: 102: Number of Steps: 5
Number of Vertices: 104: Number of Steps: 4
Number of Vertices: 106: Number of Steps: 5
Number of Vertices: 108: Number of Steps: 4
Number of Vertices: 110: Number of Steps: 5
Number of Vertices: 112: Number of Steps: 4
Number of Vertices: 114: Number of Steps: 4
Number of Vertices: 116: Number of Steps: 4
Number of Vertices: 118: Number of Steps: 4
Number of Vertices: 120: Number of Steps: 4
Number of Vertices: 122: Number of Steps: 4
Number of Vertices: 124: Number of Steps: 4
Number of Vertices: 126: Number of Steps: 4
Number of Vertices: 128: Number of Steps: 4
Number of Vertices: 130: Number of Steps: 4
Number of Vertices: 132: Number of Steps: 4
Number of Vertices: 134: Number of Steps: 4
Number of Vertices: 136: Number of Steps: 4
Number of Vertices: 138: Number of Steps: 4
Number of Vertices: 140: Number of Steps: 4
Number of Vertices: 142: Number of Steps: 4
Number of Vertices: 144: Number of Steps: 4
Number of Vertices: 146: Number of Steps: 4
Number of Vertices: 148: Number of Steps: 4
Number of Vertices: 150: Number of Steps: 4
Number of Vertices: 152: Number of Steps: 4
Number of Vertices: 154: Number of Steps: 4
Number of Vertices: 156: Number of Steps: 4
Number of Vertices: 158: Number of Steps: 4
Number of Vertices: 160: Number of Steps: 4
Number of Vertices: 162: Number of Steps: 4
Number of Vertices: 164: Number of Steps: 4
Number of Vertices: 166: Number of Steps: 4
Number of Vertices: 168: Number of Steps: 4
Number of Vertices: 170: Number of Steps: 4
Number of Vertices: 172: Number of Steps: 4
Number of Vertices: 174: Number of Steps: 4
Number of Vertices: 176: Number of Steps: 4
Number of Vertices: 178: Number of Steps: 4
Number of Vertices: 180: Number of Steps: 4
Number of Vertices: 182: Number of Steps: 4
Number of Vertices: 184: Number of Steps: 4
Number of Vertices: 186: Number of Steps: 4
Number of Vertices: 188: Number of Steps: 4
Number of Vertices: 190: Number of Steps: 4
Number of Vertices: 192: Number of Steps: 4
Number of Vertices: 194: Number of Steps: 4
Number of Vertices: 196: Number of Steps: 4
Number of Vertices: 198: Number of Steps: 4
Number of Vertices: 200: Number of Steps: 4
"""

vertices = []
steps = []

for line in output_values_2.strip().split("\n"):
    parts = line.split(":")
    vertices.append(int(parts[1].strip()))
    steps.append(int(parts[-1].strip()))

plt.figure(figsize=(8, 5))
plt.plot(vertices, steps, marker='o', linestyle='-', color='b', label="Steps vs Vertices")

plt.xlabel("Number of Vertices")
plt.ylabel("Number of Steps")
plt.title("Algorithm Termination Steps vs. Number of Vertices")
# plt.xticks(vertices)
plt.yticks(range(min(steps), max(steps) + 1))
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend()
plt.savefig('steps_vs_vertices.png')

output_values_3 = """
Number of Edges: 8: Number of Steps: 3
Number of Edges: 11: Number of Steps: 3
Number of Edges: 18: Number of Steps: 4
Number of Edges: 25: Number of Steps: 4
Number of Edges: 25: Number of Steps: 5
Number of Edges: 34: Number of Steps: 5
Number of Edges: 39: Number of Steps: 7
Number of Edges: 62: Number of Steps: 4
Number of Edges: 66: Number of Steps: 6
Number of Edges: 81: Number of Steps: 7
Number of Edges: 86: Number of Steps: 5
Number of Edges: 94: Number of Steps: 6
Number of Edges: 98: Number of Steps: 7
Number of Edges: 125: Number of Steps: 7
Number of Edges: 135: Number of Steps: 5
Number of Edges: 147: Number of Steps: 6
Number of Edges: 194: Number of Steps: 4
Number of Edges: 175: Number of Steps: 5
Number of Edges: 199: Number of Steps: 4
Number of Edges: 227: Number of Steps: 5
Number of Edges: 259: Number of Steps: 4
Number of Edges: 232: Number of Steps: 7
Number of Edges: 295: Number of Steps: 5
Number of Edges: 326: Number of Steps: 4
Number of Edges: 341: Number of Steps: 4
Number of Edges: 350: Number of Steps: 5
Number of Edges: 422: Number of Steps: 4
Number of Edges: 406: Number of Steps: 6
Number of Edges: 437: Number of Steps: 5
Number of Edges: 446: Number of Steps: 5
Number of Edges: 481: Number of Steps: 5
Number of Edges: 497: Number of Steps: 5
Number of Edges: 578: Number of Steps: 4
Number of Edges: 558: Number of Steps: 4
Number of Edges: 615: Number of Steps: 4
Number of Edges: 638: Number of Steps: 4
Number of Edges: 631: Number of Steps: 4
Number of Edges: 686: Number of Steps: 4
Number of Edges: 769: Number of Steps: 4
Number of Edges: 786: Number of Steps: 4
Number of Edges: 825: Number of Steps: 4
Number of Edges: 830: Number of Steps: 4
Number of Edges: 892: Number of Steps: 4
Number of Edges: 864: Number of Steps: 4
Number of Edges: 944: Number of Steps: 4
Number of Edges: 1023: Number of Steps: 4
Number of Edges: 1030: Number of Steps: 4
Number of Edges: 1090: Number of Steps: 4
Number of Edges: 1092: Number of Steps: 4
Number of Edges: 1185: Number of Steps: 5
Number of Edges: 1206: Number of Steps: 6
Number of Edges: 1220: Number of Steps: 6
Number of Edges: 1269: Number of Steps: 4
Number of Edges: 1358: Number of Steps: 4
Number of Edges: 1409: Number of Steps: 4
Number of Edges: 1412: Number of Steps: 4
Number of Edges: 1476: Number of Steps: 4
Number of Edges: 1554: Number of Steps: 5
Number of Edges: 1490: Number of Steps: 4
Number of Edges: 1613: Number of Steps: 4
Number of Edges: 1713: Number of Steps: 4
Number of Edges: 1699: Number of Steps: 4
Number of Edges: 1809: Number of Steps: 4
Number of Edges: 1949: Number of Steps: 4
Number of Edges: 1840: Number of Steps: 4
Number of Edges: 1958: Number of Steps: 7
Number of Edges: 2083: Number of Steps: 4
Number of Edges: 2048: Number of Steps: 5
Number of Edges: 2197: Number of Steps: 4
Number of Edges: 2217: Number of Steps: 4
Number of Edges: 2254: Number of Steps: 4
Number of Edges: 2226: Number of Steps: 4
Number of Edges: 2333: Number of Steps: 4
Number of Edges: 2419: Number of Steps: 4
Number of Edges: 2465: Number of Steps: 4
Number of Edges: 2562: Number of Steps: 6
Number of Edges: 2643: Number of Steps: 4
Number of Edges: 2591: Number of Steps: 4
Number of Edges: 2766: Number of Steps: 4
Number of Edges: 2855: Number of Steps: 5
Number of Edges: 2897: Number of Steps: 7
Number of Edges: 2882: Number of Steps: 4
Number of Edges: 3022: Number of Steps: 4
Number of Edges: 3115: Number of Steps: 4
Number of Edges: 3201: Number of Steps: 4
Number of Edges: 3170: Number of Steps: 4
Number of Edges: 3331: Number of Steps: 4
Number of Edges: 3340: Number of Steps: 5
Number of Edges: 3430: Number of Steps: 4
Number of Edges: 3487: Number of Steps: 4
Number of Edges: 3579: Number of Steps: 4
Number of Edges: 3735: Number of Steps: 4
Number of Edges: 3783: Number of Steps: 4
Number of Edges: 3759: Number of Steps: 4
Number of Edges: 3814: Number of Steps: 4
Number of Edges: 4021: Number of Steps: 4
"""

edges = []
steps = []

for line in output_values_3.strip().split("\n"):
    parts = line.split(":")
    edges.append(int(parts[1].strip()))
    steps.append(int(parts[-1].strip()))

plt.figure(figsize=(8, 5))
plt.plot(edges, steps, marker='o', linestyle='-', color='b', label="Steps vs Edges")
plt.xlabel("Number of Edges")
plt.ylabel("Number of Steps")
plt.title("Algorithm Termination Steps vs. Number of Edges")
# plt.xticks(edges)
plt.yticks(range(min(steps), max(steps) + 1))
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend()
plt.savefig('steps_vs_edges.png')

