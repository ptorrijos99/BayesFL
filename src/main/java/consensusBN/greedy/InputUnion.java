package consensusBN.greedy;

import consensusBN.ConsensusUnion;
import consensusBN.FastFusionSimilarity;
import edu.cmu.tetrad.graph.*;

import java.util.*;

/**
 * The inputs taken to their heuristic common order, on bitsets: the union G+ and the arcs of the minimal
 * I-maps by the number of inputs that hold them. The order and the I-maps are computed once, so the methods
 * that need them several times (Greedy-Ea, one run per treewidth bound) do not repeat them.
 *
 * It replaces ConsensusUnion.fusionUnion in the experiments. That one takes any sink when it builds the order
 * from which the arcs are reversed, so its I-maps may hold more arcs than the minimal ones (Peña, 2011).
 */
public final class InputUnion {

    /** The nodes in the common order, parents first. */
    public final List<Node> alpha = new ArrayList<>();
    private final int n, w;
    private final long[][] imaps;
    private final int[] rank;

    public InputUnion(List<Dag> dags) {
        List<Node> nodes = dags.get(0).getNodes();
        List<String> names = FastFusionSimilarity.names(dags.get(0));
        n = names.size();
        w = FastFusionSimilarity.words(n);
        long[][] bits = new long[dags.size()][];
        for (int i = 0; i < bits.length; i++) bits[i] = FastFusionSimilarity.toBits(dags.get(i), names);
        int[] sigma = FastFusionSimilarity.order(bits, n);
        rank = new int[n];
        for (int i = 0; i < n; i++) { alpha.add(nodes.get(sigma[i])); rank[sigma[i]] = i; }
        imaps = new long[bits.length][];
        for (int i = 0; i < bits.length; i++) imaps[i] = FastFusionSimilarity.minimalImap(bits[i], n, sigma);
    }

    /** Number of I-maps with the arc p -> v, by position in the order: count[v][p]. */
    private int[][] counts() {
        int[][] count = new int[n][n];
        for (long[] g : imaps)
            for (int v = 0; v < n; v++)
                for (int k = 0; k < w; k++)
                    for (long m = g[v * w + k]; m != 0; m &= m - 1)
                        count[rank[v]][rank[(k << 6) + Long.numberOfTrailingZeros(m)]]++;
        return count;
    }

    /** The union of the minimal I-maps. */
    public Dag union() {
        int[][] count = counts();
        Dag g = new Dag(alpha);
        for (int v = 0; v < n; v++)
            for (int p = 0; p < v; p++)
                if (count[v][p] > 0) g.addEdge(Edges.directedEdge(alpha.get(p), alpha.get(v)));
        return g;
    }

    /** The arcs of the I-maps, those held by more inputs first; equal counts follow the common order. */
    public List<Edge> byFrequency() {
        int[][] count = counts();
        List<int[]> arcs = new ArrayList<>();
        for (int v = 0; v < n; v++)
            for (int p = 0; p < v; p++)
                if (count[v][p] > 0) arcs.add(new int[]{p, v, count[v][p]});
        arcs.sort((a, b) -> b[2] - a[2]);
        List<Edge> out = new ArrayList<>();
        for (int[] a : arcs) out.add(Edges.directedEdge(alpha.get(a[0]), alpha.get(a[1])));
        return out;
    }

    /** Greedy-Ea under a maximum clique size, on the arcs of byFrequency. */
    public Dag greedyEa(List<Edge> arcs, int maxClique) {
        return ConsensusUnion.applyGreedyMaxTreewidth(alpha, arcs, String.valueOf(maxClique));
    }
}
