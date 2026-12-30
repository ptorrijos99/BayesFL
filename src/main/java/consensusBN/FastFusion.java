package consensusBN;

import edu.cmu.tetrad.graph.Dag;
import edu.cmu.tetrad.graph.Node;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Optimal fusion GES_d^h of Puerta et al. (Information Fusion 2021, Algorithms 4 to 6) on
 * bitsets: the union of the minimal I-maps of the inputs for the heuristic order, followed
 * by BES_d, which deletes every edge of the equivalence class that d-separation in all the
 * inputs allows. DAGs are flat arrays of parent sets as in {@link FastFusionSimilarity}; a
 * CPDAG is a pair of such arrays, directed parents and undirected neighbours.
 */
public final class FastFusion {

    private FastFusion() {
    }

    /** d-separation queries on one DAG, by separation in the moral graph of the ancestral set. */
    public static final class Separator {
        private final int n, w;
        private final long[] pa, ch, anc, set, seen, nb;
        private final int[] stack;

        public Separator(long[] pa, int n) {
            this.n = n;
            this.w = FastFusionSimilarity.words(n);
            this.pa = pa;
            this.ch = FastFusionSimilarity.children(pa, n);
            anc = new long[n * w];
            for (int v : topologicalOrder(pa, n)) {
                anc[v * w + (v >>> 6)] |= 1L << v;
                for (int k = 0; k < w; k++)
                    for (long m = pa[v * w + k]; m != 0; m &= m - 1) {
                        int p = ((k << 6) + Long.numberOfTrailingZeros(m)) * w;
                        for (int j = 0; j < w; j++) anc[v * w + j] |= anc[p + j];
                    }
            }
            set = new long[w];
            seen = new long[w];
            nb = new long[w];
            stack = new int[n];
        }

        /** True when x and y are d-separated given z. */
        public boolean separated(int x, int y, long[] z) {
            for (int k = 0; k < w; k++) {
                set[k] = anc[x * w + k] | anc[y * w + k];
                seen[k] = 0;
            }
            for (int k = 0; k < w; k++)
                for (long m = z[k]; m != 0; m &= m - 1) {
                    int v = ((k << 6) + Long.numberOfTrailingZeros(m)) * w;
                    for (int j = 0; j < w; j++) set[j] |= anc[v + j];
                }
            int top = 0;
            stack[top++] = x;
            seen[x >>> 6] |= 1L << x;
            while (top > 0) {
                int v = stack[--top] * w;
                for (int k = 0; k < w; k++) nb[k] = pa[v + k] | (ch[v + k] & set[k]);
                for (int k = 0; k < w; k++)
                    for (long m = ch[v + k] & set[k]; m != 0; m &= m - 1) {
                        int c = ((k << 6) + Long.numberOfTrailingZeros(m)) * w;
                        for (int j = 0; j < w; j++) nb[j] |= pa[c + j];
                    }
                if ((nb[y >>> 6] >>> y & 1) != 0) return false;
                for (int k = 0; k < w; k++)
                    for (long m = nb[k] & ~z[k] & ~seen[k]; m != 0; m &= m - 1) {
                        int u = (k << 6) + Long.numberOfTrailingZeros(m);
                        seen[k] |= 1L << u;
                        stack[top++] = u;
                    }
            }
            return true;
        }
    }

    /** A topological order of the DAG, lowest index first among the available variables. */
    public static int[] topologicalOrder(long[] pa, int n) {
        int w = FastFusionSimilarity.words(n);
        long[] ch = FastFusionSimilarity.children(pa, n);
        int[] pending = new int[n], order = new int[n];
        java.util.PriorityQueue<Integer> free = new java.util.PriorityQueue<>();
        for (int v = 0; v < n; v++) {
            for (int k = 0; k < w; k++) pending[v] += Long.bitCount(pa[v * w + k]);
            if (pending[v] == 0) free.add(v);
        }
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

    /** CPDAG of a DAG by the edge labelling of Chickering (1995): {directed parents, undirected neighbours}. */
    public static long[][] cpdag(long[] dag, int n) {
        int w = FastFusionSimilarity.words(n);
        int[] order = topologicalOrder(dag, n), rank = new int[n];
        for (int i = 0; i < n; i++) rank[order[i]] = i;
        long[] compelled = new long[n * w], undirected = new long[n * w], unknown = new long[w];
        for (int y : order) {
            int py = y * w;
            boolean any = false;
            for (int k = 0; k < w; k++) any |= (unknown[k] = dag[py + k]) != 0;
            while (any) {
                int x = -1;
                for (int k = 0; k < w; k++)
                    for (long m = unknown[k]; m != 0; m &= m - 1) {
                        int v = (k << 6) + Long.numberOfTrailingZeros(m);
                        if (x < 0 || rank[v] > rank[x]) x = v;
                    }
                int px = x * w;
                boolean outside = false;                      // a compelled w -> x with w not a parent of y
                for (int k = 0; k < w; k++) outside |= (compelled[px + k] & ~dag[py + k]) != 0;
                if (outside) {
                    for (int k = 0; k < w; k++) compelled[py + k] = dag[py + k];
                    break;
                }
                for (int k = 0; k < w; k++) {
                    compelled[py + k] |= compelled[px + k];
                    unknown[k] &= ~compelled[px + k];
                }
                boolean other = false;                        // a parent z of y, not x, that is not a parent of x
                for (int k = 0; k < w; k++) {
                    long z = dag[py + k] & ~dag[px + k];
                    if (k == x >>> 6) z &= ~(1L << x);
                    other |= z != 0;
                }
                for (int k = 0; k < w; k++) {
                    if (other) compelled[py + k] |= unknown[k];
                    else undirected[py + k] |= unknown[k];
                    unknown[k] = 0;
                }
                any = false;
            }
        }
        for (int y = 0; y < n; y++)                           // make the undirected part symmetric
            for (int k = 0; k < w; k++)
                for (long m = undirected[y * w + k]; m != 0; m &= m - 1) {
                    int x = (k << 6) + Long.numberOfTrailingZeros(m);
                    undirected[x * w + (y >>> 6)] |= 1L << y;
                }
        return new long[][]{compelled, undirected};
    }

    /** A DAG with the skeleton and v-structures of the PDAG (Dor and Tarsi 1992), or null when there is none. */
    public static long[] extension(long[] directed, long[] undirected, int n) {
        int w = FastFusionSimilarity.words(n);
        long[] out = directed.clone(), ch = FastFusionSimilarity.children(directed, n), left = new long[w];
        for (int v = 0; v < n; v++) left[v >>> 6] |= 1L << v;
        for (int step = 0; step < n; step++) {
            int found = -1;
            for (int x = 0; x < n && found < 0; x++) {
                if ((left[x >>> 6] >>> x & 1) == 0) continue;
                int px = x * w;
                boolean ok = true;
                for (int k = 0; k < w && ok; k++) ok = (ch[px + k] & left[k]) == 0;
                for (int k = 0; k < w && ok; k++)
                    for (long m = undirected[px + k] & left[k]; m != 0 && ok; m &= m - 1) {
                        int u = (k << 6) + Long.numberOfTrailingZeros(m), pu = u * w;
                        for (int j = 0; j < w && ok; j++) {
                            long others = (undirected[px + j] | directed[px + j]) & left[j];
                            if (j == u >>> 6) others &= ~(1L << u);
                            ok = (others & ~(undirected[pu + j] | directed[pu + j] | ch[pu + j])) == 0;
                        }
                    }
                if (ok) found = x;
            }
            if (found < 0) return null;
            for (int k = 0; k < w; k++) out[found * w + k] |= undirected[found * w + k] & left[k];
            left[found >>> 6] &= ~(1L << found);
        }
        return out;
    }

    /** Union of the minimal I-maps of the DAGs for the order sigma. */
    public static long[] union(long[][] dags, int n, int[] sigma) {
        long[] out = new long[dags[0].length];
        for (long[] g : dags) {
            long[] m = FastFusionSimilarity.minimalImap(g, n, sigma);
            for (int i = 0; i < out.length; i++) out[i] |= m[i];
        }
        return out;
    }

    private static final class Query {
        final long[] key;
        final int hash;

        Query(long[] key) {
            this.key = key;
            this.hash = Arrays.hashCode(key);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof Query && Arrays.equals(key, ((Query) o).key);
        }
    }

    /** State of BES_d: the current CPDAG, the separators of the inputs and the answers already known. */
    private static final class Search {
        final int n, w;
        final Separator[] inputs;
        final long[] locked;                    // pairs adjacent in some input: never separable
        final Map<Query, Boolean> known = new HashMap<>();
        long[] directed, undirected, ch;
        final long[] cond;
        final int[] na;

        Search(long[][] dags, long[] start, int n) {
            this.n = n;
            this.w = FastFusionSimilarity.words(n);
            inputs = new Separator[dags.length];
            locked = new long[n * w];
            for (int i = 0; i < dags.length; i++) {
                inputs[i] = new Separator(dags[i], n);
                long[] c = FastFusionSimilarity.children(dags[i], n);
                for (int j = 0; j < locked.length; j++) locked[j] |= dags[i][j] | c[j];
            }
            cond = new long[w];
            na = new int[n];
            load(start);
        }

        void load(long[] dag) {
            long[][] c = cpdag(dag, n);
            directed = c[0];
            undirected = c[1];
            ch = FastFusionSimilarity.children(directed, n);
        }

        boolean adjacent(int a, int b) {
            return ((undirected[a * w + (b >>> 6)] | directed[a * w + (b >>> 6)] | ch[a * w + (b >>> 6)]) >>> b & 1) != 0;
        }

        boolean separatedInAll(int x, int y, long[] z) {
            long[] key = Arrays.copyOf(z, w + 1);
            key[w] = (long) Math.min(x, y) * n + Math.max(x, y);
            Query q = new Query(key);
            Boolean answer = known.get(q);
            if (answer == null) {
                answer = true;
                for (Separator s : inputs)
                    if (!s.separated(x, y, z)) { answer = false; break; }
                known.put(q, answer);
            }
            return answer;
        }

        /** Tries Delete(x, y, H) for every H whose complement in NA is a clique; true when one was applied. */
        boolean tryDelete(int x, int y) {
            int px = x * w, py = y * w, count = 0;
            for (int k = 0; k < w; k++)
                for (long m = undirected[py + k] & (undirected[px + k] | directed[px + k] | ch[px + k]); m != 0; m &= m - 1)
                    na[count++] = (k << 6) + Long.numberOfTrailingZeros(m);
            for (int k = 0; k < w; k++) cond[k] = directed[py + k];
            cond[x >>> 6] &= ~(1L << x);
            return extend(x, y, count, 0, new int[count], 0);
        }

        /** kept[0..size) is a clique of NA that stays next to y; the rest of NA is H. */
        private boolean extend(int x, int y, int count, int from, int[] kept, int size) {
            if (separatedInAll(x, y, cond)) {
                apply(x, y, count, kept, size);
                return true;
            }
            for (int j = from; j < count; j++) {
                int v = na[j];
                boolean clique = true;
                for (int i = 0; i < size && clique; i++) clique = adjacent(v, kept[i]);
                if (!clique) continue;
                kept[size] = v;
                cond[v >>> 6] |= 1L << v;
                boolean done = extend(x, y, count, j + 1, kept, size + 1);
                cond[v >>> 6] &= ~(1L << v);
                if (done) return true;
            }
            return false;
        }

        private void apply(int x, int y, int count, int[] kept, int size) {
            undirected[x * w + (y >>> 6)] &= ~(1L << y);
            undirected[y * w + (x >>> 6)] &= ~(1L << x);
            directed[y * w + (x >>> 6)] &= ~(1L << x);
            for (int j = 0; j < count; j++) {
                int h = na[j];
                boolean stays = false;
                for (int i = 0; i < size && !stays; i++) stays = kept[i] == h;
                if (stays) continue;
                orient(y, h);
                if ((undirected[x * w + (h >>> 6)] >>> h & 1) != 0) orient(x, h);
            }
            long[] dag = extension(directed, undirected, n);
            if (dag == null) throw new IllegalStateException("Delete(" + x + ", " + y + ") left a PDAG without extension");
            load(dag);
        }

        private void orient(int tail, int head) {
            undirected[tail * w + (head >>> 6)] &= ~(1L << head);
            undirected[head * w + (tail >>> 6)] &= ~(1L << tail);
            directed[head * w + (tail >>> 6)] |= 1L << tail;
        }

        long[] run() {
            for (boolean deleted = true; deleted; ) {
                deleted = false;
                for (int x = 0; x < n && !deleted; x++)
                    for (int k = 0; k < w && !deleted; k++)
                        for (long m = (undirected[x * w + k] | ch[x * w + k]) & ~locked[x * w + k]; m != 0 && !deleted; m &= m - 1)
                            deleted = tryDelete(x, (k << 6) + Long.numberOfTrailingZeros(m));
            }
            return extension(directed, undirected, n);
        }
    }

    /** BES_d from the DAG start, an I-map of the intersection of the independence models of the inputs. */
    public static long[] bes(long[][] inputs, long[] start, int n) {
        return new Search(inputs, start, n).run();
    }

    /** Optimal fusion GES_d^h: heuristic order, union of the minimal I-maps, BES_d. */
    public static long[] optimal(long[][] inputs, int n) {
        return bes(inputs, union(inputs, n, FastFusionSimilarity.order(inputs, n)), n);
    }

    public static Dag optimal(List<Dag> dags) {
        List<Node> nodes = dags.get(0).getNodes();
        List<String> names = FastFusionSimilarity.names(dags.get(0));
        int n = names.size(), w = FastFusionSimilarity.words(n);
        long[][] bits = new long[dags.size()][];
        for (int d = 0; d < bits.length; d++) bits[d] = FastFusionSimilarity.toBits(dags.get(d), names);
        long[] best = optimal(bits, n);
        Dag out = new Dag(nodes);
        for (int v = 0; v < n; v++)
            for (int k = 0; k < w; k++)
                for (long m = best[v * w + k]; m != 0; m &= m - 1)
                    out.addDirectedEdge(nodes.get((k << 6) + Long.numberOfTrailingZeros(m)), nodes.get(v));
        return out;
    }
}
