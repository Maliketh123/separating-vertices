"""How many (s,t) pairs are needed? n=7 exhaustive, n=8..12 sampled."""
import random
import networkx as nx
from multipair2 import min_pairs_needed


def main():
    hist = {}
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n != 7 or not nx.is_connected(G):
            continue
        k, _, _ = min_pairs_needed(G)
        hist[k] = hist.get(k, 0) + 1
    print("n=7, all 853 connected graphs: min #pairs ->", dict(sorted(hist.items())))

    rng = random.Random(11)
    for n in range(8, 13):
        hist = {}
        tried = 0
        for p in (0.25, 0.4, 0.6, 0.85):
            for _ in range(8):
                G = nx.gnp_random_graph(n, p, seed=rng.randrange(10**6))
                if not nx.is_connected(G):
                    continue
                tried += 1
                k, _, _ = min_pairs_needed(G)
                hist[k] = hist.get(k, 0) + 1
        print(f"n={n}, {tried} random connected: min #pairs ->", dict(sorted(hist.items())))

    # sparse / structured large cases, where it should be hardest
    print()
    for G, name in [
        (nx.path_graph(12), "P12"),
        (nx.cycle_graph(12), "C12"),
        (nx.star_graph(11), "K1,11"),
        (nx.balanced_tree(2, 3), "binary tree depth 3"),
        (nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 4)), "grid 3x4"),
        (nx.lollipop_graph(5, 5), "lollipop 5,5"),
        (nx.barbell_graph(4, 4), "barbell 4,4"),
        (nx.complete_bipartite_graph(4, 5), "K4,5"),
    ]:
        G = nx.convert_node_labels_to_integers(G)
        k, combo, uni = min_pairs_needed(G)
        total = G.number_of_nodes() * (G.number_of_nodes() - 1) // 2
        print(f"{name:22s} n={G.number_of_nodes():2d}  separable pairs={len(uni)}/{total}  "
              f"min #pairs={k}  e.g. {combo}")


if __name__ == "__main__":
    main()
