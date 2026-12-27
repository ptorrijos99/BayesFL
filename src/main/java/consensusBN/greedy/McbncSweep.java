package consensusBN.greedy;

import edu.cmu.tetrad.graph.*;

import java.util.*;

/**
 * MCBNC as published (AAAI 2026, Algorithm 1) on bit sets: the pruning of the CPDAG of the union G+ by the
 * valid deletions of backward equivalence search, each scored by the mean minimum cut that separates its two
 * ends in the inputs. The deletion of lowest cost is applied, the CPDAG is rebuilt, and the arcs of its cuts
 * leave the inputs.
 *
 * It takes the same decisions as MinCutTreeWidthUnion without its cut cache, up to the order in which equal
 * costs are visited: the minimum cut nearest to its source is unique, so the way it is found does not matter.
 * Cuts are kept between steps, and computed again only when an arc among the ancestors involved has left the
 * input, which changes no value.
 */
public final class McbncSweep {

    private static final long MAX_STORED = Long.getLong("mcbncStored", 150_000_000L);   // cut sizes kept in memory

    private final int n, words, r, maxSize;
    private final List<Node> nodes;
    private final Random random = new Random(0);

    // Inputs: parents and ancestors (each node included) of every node, as bit sets
    private final long[][][] parents, ancestors;
    // Heads of the arcs that left each input, with the step at which they did
    private final List<List<int[]>> removed = new ArrayList<>();
    private int now = 0;

    // The CPDAG: compelled parents and children, undirected neighbours, all adjacent nodes
    private final long[][] par, chi, und, adj;

    private final Map<Long, Operator> operators = new HashMap<>();
    private long stored = 0;

    // Last deletion applied, for the tests
    int lastX = -1, lastY = -1, lastCost = -1;
    long[] lastH;

    // Scratch of the flow computation
    private final long[][] link, flow;
    private final long[] anc, side, frontier;
    private final int[] from, queue;

    /** Deletions of x - y (or x -> y) with every admissible H, and what is known of their cuts. */
    private final class Operator {
        long[] parY, naYX;          // the local structure they were built for
        long[][] cond;              // conditioning set of each H
        long[][] h;
        short[][] size;             // cut size in the first inputs, as far as they were needed
        int[] known, version;
        int linksInside;            // links among NaYX: links only disappear, so the same count is the same graph
    }

    public McbncSweep(List<Dag> dags, Dag union, int maxSize) {
        this.maxSize = maxSize;
        nodes = union.getNodes();
        n = nodes.size();
        words = (n + 63) >>> 6;
        r = dags.size();
        Map<String, Integer> index = new HashMap<>();
        for (int i = 0; i < n; i++) index.put(nodes.get(i).getName(), i);
        parents = new long[r][][];
        ancestors = new long[r][][];
        for (int i = 0; i < r; i++) {
            parents[i] = parentsOf(dags.get(i), index);
            ancestors[i] = ancestorsOf(parents[i]);
            removed.add(new ArrayList<>());
        }
        par = parentsOf(union, index);
        chi = new long[n][words];
        und = new long[n][words];
        adj = new long[n][words];
        link = new long[n][words];
        flow = new long[n][words];
        anc = new long[words];
        side = new long[words];
        frontier = new long[words];
        from = new int[n];
        queue = new int[n];
        rebuild();
    }

    public int edges() {
        int c = 0;
        for (long[] a : adj) for (long w : a) c += Long.bitCount(w);
        return c / 2;
    }

    /** The current CPDAG. */
    public Graph cpdag() {
        Graph g = new EdgeListGraph(nodes);
        for (int v = 0; v < n; v++) {
            for (int p : list(par[v])) g.addDirectedEdge(nodes.get(p), nodes.get(v));
            for (int u : list(und[v])) if (u < v) g.addUndirectedEdge(nodes.get(u), nodes.get(v));
        }
        return g;
    }

    /** Applies the deletion of lowest cost; false when no link is left. */
    public boolean step() {
        List<int[]> ends = new ArrayList<>();
        for (int y = 0; y < n; y++) {
            for (int x : list(par[y])) ends.add(new int[]{x, y});
            for (int x : list(und[y])) ends.add(new int[]{x, y});
        }
        if (ends.isEmpty()) return false;
        Collections.shuffle(ends, random);          // equal costs are resolved at random

        int best = Integer.MAX_VALUE, bestK = -1;
        Operator bestOp = null;
        int bx = -1, by = -1;
        for (int[] e : ends) {
            Operator op = operator(e[0], e[1]);
            for (int k = 0; k < op.cond.length; k++) {
                int c = cost(op, k, e[0], e[1], best);
                if (c < best) { best = c; bestOp = op; bestK = k; bx = e[0]; by = e[1]; }
            }
        }

        // The arcs of the cuts leave the inputs
        now++;
        for (int i = 0; i < r; i++) {
            if (cut(i, bx, by, bestOp.cond[bestK]) == 0) continue;
            boolean changed = false;
            for (int u : list(side)) {
                for (int v : list(link[u])) {
                    if (has(side, v)) continue;
                    if (has(parents[i][v], u)) { clear(parents[i][v], u); removed.get(i).add(new int[]{now, v}); changed = true; }
                    if (has(parents[i][u], v)) { clear(parents[i][u], v); removed.get(i).add(new int[]{now, u}); changed = true; }
                }
            }
            if (changed) ancestors[i] = ancestorsOf(parents[i]);
        }

        // Delete(x, y, H): the link goes, and the links from x and y to H point to H
        clear(par[by], bx); clear(und[by], bx); clear(und[bx], by);
        for (int h : list(bestOp.h[bestK])) {
            clear(und[by], h); clear(und[h], by); set(par[h], by);
            if (has(und[bx], h)) { clear(und[bx], h); clear(und[h], bx); set(par[h], bx); }
        }
        rebuild();
        forget(bx, by);
        forget(by, bx);
        lastH = bestOp.h[bestK];
        lastX = bx; lastY = by; lastCost = best;
        return true;
    }

    // ------------------------------------------------------------------ operators

    private Operator operator(int x, int y) {
        long[] na = new long[words];
        for (int w = 0; w < words; w++) na[w] = und[y][w] & adj[x][w];
        long key = (long) x * n + y;
        Operator op = operators.get(key);
        int links = 0;
        for (int v : list(na)) for (int w = 0; w < words; w++) links += Long.bitCount(adj[v][w] & na[w]);
        if (op != null && op.linksInside == links && Arrays.equals(op.naYX, na) && Arrays.equals(op.parY, par[y])) return op;
        forget(x, y);
        op = new Operator();
        op.linksInside = links;
        op.naYX = na;
        op.parY = par[y].clone();

        List<Integer> free = new ArrayList<>();
        for (int v : list(na)) free.add(v);
        if (free.size() > maxSize) {
            Collections.shuffle(free, random);
            free = free.subList(0, maxSize);
        }
        List<long[]> cond = new ArrayList<>(), hs = new ArrayList<>();
        for (int mask = 0; mask < 1 << free.size(); mask++) {
            long[] h = new long[words], rest = na.clone();
            for (int b = 0; b < free.size(); b++) if ((mask >> b & 1) != 0) { set(h, free.get(b)); clear(rest, free.get(b)); }
            if (!isClique(rest)) continue;
            for (int w = 0; w < words; w++) rest[w] |= par[y][w];
            clear(rest, x);
            cond.add(rest);
            hs.add(h);
        }
        op.cond = cond.toArray(new long[0][]);
        op.h = hs.toArray(new long[0][]);
        op.size = new short[op.cond.length][];
        op.known = new int[op.cond.length];
        op.version = new int[op.cond.length];
        operators.put(key, op);
        return op;
    }

    private void forget(int x, int y) {
        Operator op = operators.remove((long) x * n + y);
        if (op != null) for (short[] s : op.size) if (s != null) stored -= s.length;
    }

    private boolean isClique(long[] s) {
        for (int v : list(s)) for (int w = 0; w < words; w++) {
            long other = s[w] & ~adj[v][w];
            if (w == v >>> 6) other &= ~(1L << v);
            if (other != 0) return false;
        }
        return true;
    }

    /** Sum of the cuts of the k-th set over the inputs, or some value not below "enough" once it reaches it. */
    private int cost(Operator op, int k, int x, int y, int enough) {
        short[] size = op.size[k];
        long[] cond = op.cond[k];
        int known = op.known[k], sum = 0;
        if (known > 0 && op.version[k] < now) {
            boolean[] stale = null;
            for (int i = 0; i < known; i++) {
                if (touched(i, op.version[k], x, y, cond)) {
                    if (stale == null) stale = new boolean[known];
                    stale[i] = true;
                } else sum += size[i];
            }
            if (sum >= enough) return sum;
            if (stale != null) for (int i = 0; i < known; i++) if (stale[i]) sum += size[i] = (short) cut(i, x, y, cond);
            op.version[k] = now;
        } else {
            for (int i = 0; i < known; i++) sum += size[i];
        }
        if (sum >= enough || known == r) return sum;
        if (size == null && stored < MAX_STORED) {
            size = op.size[k] = new short[r];
            stored += r;
        }
        while (known < r && sum < enough) {
            int c = cut(known, x, y, cond);
            if (size != null) size[known] = (short) c;
            sum += c;
            known++;
        }
        if (size != null) { op.known[k] = known; op.version[k] = now; }
        return sum;
    }

    // ------------------------------------------------------------------ minimum cuts

    /** Whether an arc into one of the ancestors that the cut depends on has left the input since the version. */
    private boolean touched(int i, int version, int x, int y, long[] cond) {
        List<int[]> gone = removed.get(i);
        if (gone.isEmpty() || gone.get(gone.size() - 1)[0] <= version) return false;
        ancestral(i, x, y, cond);
        for (int q = gone.size() - 1; q >= 0 && gone.get(q)[0] > version; q--) if (has(anc, gone.get(q)[1])) return true;
        return false;
    }

    private void ancestral(int i, int x, int y, long[] cond) {
        long[][] a = ancestors[i];
        for (int w = 0; w < words; w++) anc[w] = a[x][w] | a[y][w];
        for (int w = 0; w < words; w++)
            for (long b = cond[w]; b != 0; b &= b - 1) {
                long[] av = a[(w << 6) + Long.numberOfTrailingZeros(b)];
                for (int q = 0; q < words; q++) anc[q] |= av[q];
            }
    }

    /**
     * Size of the minimum cut between y and x in the moralized ancestral graph of input i without the
     * conditioning nodes. It leaves the side of y in "side" and the moral links in "link".
     */
    private int cut(int i, int x, int y, long[] cond) {
        ancestral(i, x, y, cond);
        long[][] p = parents[i];
        for (int w = 0; w < words; w++)
            for (long b = anc[w]; b != 0; b &= b - 1) {
                int v = (w << 6) + Long.numberOfTrailingZeros(b);
                Arrays.fill(link[v], 0);
                Arrays.fill(flow[v], 0);
            }
        for (int w = 0; w < words; w++)
            for (long b = anc[w]; b != 0; b &= b - 1) {
                int v = (w << 6) + Long.numberOfTrailingZeros(b);
                long[] pv = p[v];
                for (int w2 = 0; w2 < words; w2++) {
                    link[v][w2] |= pv[w2];
                    for (long c = pv[w2]; c != 0; c &= c - 1) {
                        int u = (w2 << 6) + Long.numberOfTrailingZeros(c);
                        long[] lu = link[u];
                        for (int q = 0; q < words; q++) lu[q] |= pv[q];
                        set(lu, v);
                        clear(lu, u);
                    }
                }
            }
        // Augmenting paths of one unit from y, never through the conditioning nodes
        for (int size = 0; ; size++) {
            System.arraycopy(cond, 0, side, 0, words);
            set(side, y);
            int head = 0, tail = 0;
            queue[tail++] = y;
            boolean reached = false;
            while (head < tail && !reached) {
                int u = queue[head++];
                for (int w = 0; w < words; w++) {
                    long next = link[u][w] & ~flow[u][w] & ~side[w];
                    side[w] |= next;
                    for (; next != 0; next &= next - 1) {
                        int v = (w << 6) + Long.numberOfTrailingZeros(next);
                        from[v] = u;
                        queue[tail++] = v;
                        if (v == x) reached = true;
                    }
                }
            }
            if (!reached) {
                for (int w = 0; w < words; w++) side[w] &= ~cond[w];
                for (int w = 0; w < words; w++)          // the conditioning nodes are not part of the graph
                    for (long b = side[w]; b != 0; b &= b - 1) {
                        long[] lu = link[(w << 6) + Long.numberOfTrailingZeros(b)];
                        for (int q = 0; q < words; q++) lu[q] &= ~cond[q];
                    }
                return size;
            }
            for (int v = x; v != y; v = from[v]) {
                int u = from[v];
                if (has(flow[v], u)) clear(flow[v], u);
                else set(flow[u], v);
            }
        }
    }

    // ------------------------------------------------------------------ equivalence class

    /** CPDAG of the class of the current PDAG: its unshielded colliders and the rules of Meek. */
    private void rebuild() {
        for (long[] a : chi) Arrays.fill(a, 0);
        for (long[] a : adj) Arrays.fill(a, 0);
        for (int v = 0; v < n; v++) {
            for (int p : list(par[v])) { set(adj[v], p); set(adj[p], v); }
            for (int u : list(und[v])) { set(adj[v], u); set(adj[u], v); }
        }
        long[][] fixed = new long[n][words];
        for (int v = 0; v < n; v++)
            for (int a : list(par[v]))
                for (int w = 0; w < words; w++) {
                    long other = par[v][w] & ~adj[a][w];
                    if (w == a >>> 6) other &= ~(1L << a);
                    if (other != 0) { set(fixed[v], a); break; }
                }
        for (int v = 0; v < n; v++) {
            System.arraycopy(adj[v], 0, und[v], 0, words);
            System.arraycopy(fixed[v], 0, par[v], 0, words);
        }
        for (int v = 0; v < n; v++) for (int p : list(par[v])) { set(chi[p], v); clear(und[v], p); clear(und[p], v); }
        boolean changed = true;
        while (changed) {
            changed = false;
            for (int x = 0; x < n; x++)
                for (int y : list(und[x])) if (has(und[x], y) && compelled(x, y)) {
                    clear(und[x], y); clear(und[y], x);
                    set(par[y], x); set(chi[x], y);
                    changed = true;
                }
        }
    }

    private boolean compelled(int x, int y) {
        for (int w = 0; w < words; w++) {
            long a = par[x][w] & ~adj[y][w];                // z -> x - y, z and y not adjacent
            if (a != 0) return true;
            if ((chi[x][w] & par[y][w]) != 0) return true;  // x -> z -> y
        }
        long[] both = new long[words];                      // x - z -> y and x - u -> y, z and u not adjacent
        for (int w = 0; w < words; w++) both[w] = und[x][w] & par[y][w];
        return !isClique(both);
    }

    // ------------------------------------------------------------------ bit sets

    private long[][] parentsOf(Dag g, Map<String, Integer> index) {
        long[][] p = new long[n][words];
        for (Edge e : g.getEdges())
            set(p[index.get(Edges.getDirectedEdgeHead(e).getName())], index.get(Edges.getDirectedEdgeTail(e).getName()));
        return p;
    }

    private long[][] ancestorsOf(long[][] p) {
        long[][] a = new long[n][];
        for (int v = 0; v < n; v++) ancestorsOf(v, p, a);
        return a;
    }

    private void ancestorsOf(int v, long[][] p, long[][] a) {
        if (a[v] != null) return;
        long[] s = new long[words];
        set(s, v);
        for (int u : list(p[v])) {
            ancestorsOf(u, p, a);
            for (int w = 0; w < words; w++) s[w] |= a[u][w];
        }
        a[v] = s;
    }

    private static boolean has(long[] s, int i) { return (s[i >>> 6] >>> i & 1) != 0; }

    private static void set(long[] s, int i) { s[i >>> 6] |= 1L << i; }

    private static void clear(long[] s, int i) { s[i >>> 6] &= ~(1L << i); }

    private static int[] list(long[] s) {
        int c = 0;
        for (long w : s) c += Long.bitCount(w);
        int[] out = new int[c];
        c = 0;
        for (int w = 0; w < s.length; w++)
            for (long b = s[w]; b != 0; b &= b - 1) out[c++] = (w << 6) + Long.numberOfTrailingZeros(b);
        return out;
    }

    // ------------------------------------------------------------------ for the tests

    long[][] inputParents(int i) { return parents[i]; }

    List<Node> nodes() { return nodes; }
}
