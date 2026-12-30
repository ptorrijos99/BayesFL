package consensusBN;

import edu.cmu.tetrad.graph.Dag;
import edu.cmu.tetrad.graph.Edge;
import edu.cmu.tetrad.graph.Edges;
import edu.cmu.tetrad.graph.Node;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

/**
 * Fusion Similarity (Puerta et al., Information Fusion 2021, Algorithm 7) on bitsets.
 *
 * The order comes from the greedy heuristic of {@link AlphaOrder} and each DAG is turned
 * into its minimal I-map for that order by Method A. Two differences with
 * {@code Utils.fusionSimilarityList}: ties are broken by a fixed rule, so the value does
 * not change between runs, and the order fed to Method A is the one of Peña (2011), so
 * the I-map is always minimal ({@link BetaToAlpha} sometimes keeps extra arcs).
 *
 * For any common order s the distance equals 2|G1s u G2s| - |G1| - |G2|: twice the size
 * of the fusion of the pair minus the sizes of the two DAGs.
 *
 * A DAG is a flat array of parent sets, variable v in the words [v*w, (v+1)*w) with
 * w = words(n).
 */
public final class FastFusionSimilarity {

    private FastFusionSimilarity() {}

    public static int fsim(Dag g1, Dag g2) {
        int[] t = terms(g1, g2);
        return t[0] + t[1] + t[2] + t[3];
    }

    /** |E1s \ E2s|, |E2s \ E1s|, |E1s \ E1|, |E2s \ E2| over skeletons, s the common order. */
    public static int[] terms(Dag g1, Dag g2) {
        List<String> names = names(g1);
        return terms(toBits(g1, names), toBits(g2, names), names.size());
    }

    /** Mean of the pairwise distances from g to the inputs. */
    public static double mean(Dag g, List<Dag> inputs) {
        List<String> names = names(g);
        long[] a = toBits(g, names);
        double sum = 0;
        for (Dag input : inputs)
            for (int t : terms(a, toBits(input, names), names.size())) sum += t;
        return sum / inputs.size();
    }

    /**
     * Arcs held by more than quota*r of the inputs once each is the minimal I-map for the
     * heuristic order of the whole set. Quota 0 is the fusion; quota 0.5 minimises, among
     * the DAGs compatible with that order, the sum of the distances to the inputs taken
     * with that order, because the sum then splits into one term per arc.
     */
    public static Dag consensus(List<Dag> dags, double quota) {
        List<Node> nodes = dags.get(0).getNodes();
        List<String> names = names(dags.get(0));
        int n = names.size(), w = words(n), r = dags.size();
        long[][] bits = new long[r][];
        for (int d = 0; d < r; d++) bits[d] = toBits(dags.get(d), names);
        int[] sigma = order(bits, n);
        int[] votes = new int[n * n];
        for (long[] b : bits) {
            long[] imap = minimalImap(b, n, sigma);
            for (int v = 0; v < n; v++)
                for (int k = 0; k < w; k++)
                    for (long m = imap[v * w + k]; m != 0; m &= m - 1)
                        votes[v * n + (k << 6) + Long.numberOfTrailingZeros(m)]++;
        }
        Dag out = new Dag(nodes);
        for (int v = 0; v < n; v++)
            for (int p = 0; p < n; p++)
                if (votes[v * n + p] > quota * r) out.addDirectedEdge(nodes.get(p), nodes.get(v));
        return out;
    }

    public static int[] terms(long[] a, long[] b, int n) {
        return terms(a, b, n, order(new long[][]{a, b}, n));
    }

    /** The four terms when both DAGs are taken to the given order instead of the heuristic one. */
    public static int[] terms(long[] a, long[] b, int n, int[] sigma) {
        long[] sa = minimalImap(a, n, sigma), sb = minimalImap(b, n, sigma);
        long[] ca = children(a, n), cb = children(b, n);
        int[] t = new int[4];
        for (int i = 0; i < sa.length; i++) {
            t[0] += Long.bitCount(sa[i] & ~sb[i]);
            t[1] += Long.bitCount(sb[i] & ~sa[i]);
            t[2] += Long.bitCount(sa[i] & ~(a[i] | ca[i]));
            t[3] += Long.bitCount(sb[i] & ~(b[i] | cb[i]));
        }
        return t;
    }

    /** The four terms with the order of the optimal fusion of the pair (heuristic order and BES_d), as in Algorithm 7. */
    public static int[] termsOptimal(long[] a, long[] b, int n) {
        return terms(a, b, n, FastFusion.topologicalOrder(FastFusion.optimal(new long[][]{a, b}, n), n));
    }

    /** FSim as the paper defines it, through the optimal fusion of the two DAGs. */
    public static int fsimOptimal(Dag g1, Dag g2) {
        List<String> names = names(g1);
        int total = 0;
        for (int t : termsOptimal(toBits(g1, names), toBits(g2, names), names.size())) total += t;
        return total;
    }

    public static int words(int n) {
        return (n + 63) >>> 6;
    }

    public static List<String> names(Dag g) {
        List<String> names = new ArrayList<>();
        for (Node v : g.getNodes()) names.add(v.getName());
        return names;
    }

    /** Parent sets of g with the variables indexed as in names (those of g when null). */
    public static long[] toBits(Dag g, List<String> names) {
        if (names == null) names = names(g);
        Map<String, Integer> index = new HashMap<>();
        for (int i = 0; i < names.size(); i++) index.put(names.get(i), i);
        int w = words(names.size());
        long[] pa = new long[names.size() * w];
        for (Edge e : g.getEdges()) {
            int tail = index.get(Edges.getDirectedEdgeTail(e).getName());
            int head = index.get(Edges.getDirectedEdgeHead(e).getName());
            pa[head * w + (tail >>> 6)] |= 1L << tail;
        }
        return pa;
    }

    public static long[] children(long[] pa, int n) {
        int w = words(n);
        long[] ch = new long[pa.length];
        for (int v = 0; v < n; v++)
            for (int k = 0; k < w; k++)
                for (long m = pa[v * w + k]; m != 0; m &= m - 1)
                    ch[((k << 6) + Long.numberOfTrailingZeros(m)) * w + (v >>> 6)] |= 1L << v;
        return ch;
    }

    /** A topological order of the DAG that takes, among the available variables, the one with the lowest key. */
    private static int[] topologicalOrder(long[] pa, long[] ch, int n, int[] key) {
        int w = words(n);
        int[] pending = new int[n];
        PriorityQueue<Integer> free = new PriorityQueue<>((x, y) -> key[x] != key[y] ? key[x] - key[y] : x - y);
        for (int v = 0; v < n; v++) {
            for (int k = 0; k < w; k++) pending[v] += Long.bitCount(pa[v * w + k]);
            if (pending[v] == 0) free.add(v);
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) {
            int v = free.remove();
            order[i] = v;
            for (int k = 0; k < w; k++)
                for (long m = ch[v * w + k]; m != 0; m &= m - 1) {
                    int c = (k << 6) + Long.numberOfTrailingZeros(m);
                    if (--pending[c] == 0) free.add(c);
                }
        }
        return order;
    }

    /**
     * Greedy heuristic order for a set of DAGs: the variable that is cheapest to turn into
     * a sink of every DAG goes last, it is made a sink and removed, and so on.
     */
    public static int[] order(long[][] dags, int n) {
        int w = words(n), r = dags.length;
        long[][] pa = new long[r][], ch = new long[r][];
        int[][] position = new int[r][n], cost = new int[r][n];
        int[] total = new int[n], identity = new int[n];
        long[] scratch = new long[w];
        for (int d = 0; d < r; d++) {
            pa[d] = dags[d].clone();
            ch[d] = children(pa[d], n);
            int[] topo = topologicalOrder(pa[d], ch[d], n, identity);
            for (int i = 0; i < n; i++) position[d][topo[i]] = i;
            for (int v = 0; v < n; v++) total[v] += cost[d][v] = sinkCost(pa[d], ch[d], v, w, scratch);
        }
        boolean[] removed = new boolean[n];
        int[] sigma = new int[n];
        for (int step = n - 1; step >= 0; step--) {
            int x = -1;
            for (int v = 0; v < n; v++)
                if (!removed[v] && (x < 0 || total[v] < total[x])) x = v;
            sigma[step] = x;
            removed[x] = true;
            for (int d = 0; d < r; d++) {
                long[] changed = makeSinkAndRemove(pa[d], ch[d], position[d], x, w);
                for (int k = 0; k < w; k++)
                    for (long m = changed[k]; m != 0; m &= m - 1) {
                        int v = (k << 6) + Long.numberOfTrailingZeros(m);
                        int c = sinkCost(pa[d], ch[d], v, w, scratch);
                        total[v] += c - cost[d][v];
                        cost[d][v] = c;
                    }
            }
        }
        return sigma;
    }

    /** Arcs reversed and added when x becomes a sink, as counted by AlphaOrder.computeNext. */
    private static int sinkCost(long[] pa, long[] ch, int x, int w, long[] union) {
        int cost = -1, px = x * w;
        java.util.Arrays.fill(union, 0);
        for (int k = 0; k < w; k++)
            for (long m = ch[px + k]; m != 0; m &= m - 1) {
                int pc = ((k << 6) + Long.numberOfTrailingZeros(m)) * w;
                cost++;
                for (int j = 0; j < w; j++) {
                    cost += Long.bitCount(pa[px + j] & ~pa[pc + j]);
                    union[j] |= pa[pc + j];
                }
            }
        union[x >>> 6] &= ~(1L << x);
        for (int j = 0; j < w; j++) cost += Long.bitCount(union[j] & ~(pa[px + j] | ch[px + j]));
        return cost;
    }

    /**
     * Reverses the arcs that leave x, in topological order of its children and keeping each
     * reversed arc covered, then drops x. Returns the variables whose sink cost may have changed.
     */
    private static long[] makeSinkAndRemove(long[] pa, long[] ch, int[] position, int x, int w) {
        int px = x * w;
        List<Integer> kids = new ArrayList<>();
        for (int k = 0; k < w; k++)
            for (long m = ch[px + k]; m != 0; m &= m - 1) kids.add((k << 6) + Long.numberOfTrailingZeros(m));
        kids.sort((a, b) -> position[a] - position[b]);
        for (int c : kids) {
            int pc = c * w;
            pa[pc + (x >>> 6)] &= ~(1L << x);
            for (int k = 0; k < w; k++) {
                long ofC = pa[pc + k], ofX = pa[px + k];
                for (long m = ofX & ~ofC; m != 0; m &= m - 1)
                    ch[((k << 6) + Long.numberOfTrailingZeros(m)) * w + (c >>> 6)] |= 1L << c;
                for (long m = ofC & ~ofX; m != 0; m &= m - 1)
                    ch[((k << 6) + Long.numberOfTrailingZeros(m)) * w + (x >>> 6)] |= 1L << x;
                pa[pc + k] = pa[px + k] = ofC | ofX;
            }
            pa[px + (c >>> 6)] |= 1L << c;
            ch[pc + (x >>> 6)] |= 1L << x;
            ch[px + (c >>> 6)] &= ~(1L << c);
        }
        long[] changed = new long[w];
        for (int k = 0; k < w; k++) {
            changed[k] = pa[px + k];
            for (long m = pa[px + k]; m != 0; m &= m - 1)
                ch[((k << 6) + Long.numberOfTrailingZeros(m)) * w + (x >>> 6)] &= ~(1L << x);
            pa[px + k] = 0;
        }
        return changed;
    }

    /**
     * Order consistent with the DAG and as close to sigma as possible: Construct beta in
     * Peña (2011), which takes the sink that is rightmost in sigma. With an arbitrary
     * sink, as in Matzkevich and Abramson, Method A may return an I-map that is not minimal.
     */
    public static int[] closestOrder(long[] pa, long[] ch, int n, int[] rank) {
        int w = words(n);
        int[] pending = new int[n];
        PriorityQueue<Integer> sinks = new PriorityQueue<>((x, y) -> rank[y] - rank[x]);
        for (int v = 0; v < n; v++) {
            for (int k = 0; k < w; k++) pending[v] += Long.bitCount(ch[v * w + k]);
            if (pending[v] == 0) sinks.add(v);
        }
        int[] beta = new int[n];
        for (int left = n - 1; left >= 0; left--) {
            int a = sinks.remove(), i = left;
            for (; i + 1 < n; i++) {
                int b = beta[i + 1];
                if ((pa[b * w + (a >>> 6)] >>> a & 1) != 0 || rank[a] < rank[b]) break;
                beta[i] = b;
            }
            beta[i] = a;
            for (int k = 0; k < w; k++)
                for (long m = pa[a * w + k]; m != 0; m &= m - 1) {
                    int p = (k << 6) + Long.numberOfTrailingZeros(m);
                    if (--pending[p] == 0) sinks.add(p);
                }
        }
        return beta;
    }

    /** Minimal I-map of the DAG for the order sigma (Method A), by covered arc reversals. */
    public static long[] minimalImap(long[] dag, int n, int[] sigma) {
        int w = words(n);
        long[] pa = dag.clone();
        int[] rank = new int[n];
        for (int i = 0; i < n; i++) rank[sigma[i]] = i;
        int[] beta = closestOrder(pa, children(pa, n), n, rank);
        int[] placed = new int[n];
        for (int size = 0; size < n; size++) {
            int y = beta[size], py = y * w;
            int i = size;
            for (; i > 0 && rank[placed[i - 1]] > rank[y]; i--) {
                int z = placed[i - 1], pz = z * w;
                if ((pa[py + (z >>> 6)] >>> z & 1) != 0) {
                    pa[py + (z >>> 6)] &= ~(1L << z);
                    for (int k = 0; k < w; k++) pa[py + k] = pa[pz + k] = pa[py + k] | pa[pz + k];
                    pa[pz + (y >>> 6)] |= 1L << y;
                }
                placed[i] = z;
            }
            placed[i] = y;
        }
        return pa;
    }
}
