package consensusBN.greedy;

import consensusBN.MinCutTreeWidthUnion;
import edu.cmu.tetrad.graph.*;
import org.albacete.simd.threads.GESThread;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Method;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/** Every step of McbncSweep against the operators and the cuts of the original implementation. */
class McbncSweepTest {

    static final int MAX_H = 10;

    static List<Dag> randomInputs(int n, int r, double keep, long seed) {
        Random rnd = new Random(seed);
        List<Dag> out = new ArrayList<>();
        boolean[][] base = new boolean[n][n];
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) base[i][j] = rnd.nextDouble() < 2.6 / n;
        for (int k = 0; k < r; k++) {
            List<Node> nodes = new ArrayList<>();                      // each input with its own node objects
            for (int i = 0; i < n; i++) nodes.add(new GraphNode("V" + i));
            List<Integer> order = new ArrayList<>();
            for (int i = 0; i < n; i++) order.add(i);
            if (k % 2 == 1) for (int s = 0; s < n / 2; s++) Collections.swap(order, rnd.nextInt(n), rnd.nextInt(n));
            Dag d = new Dag(nodes);
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++)
                if (base[i][j] ? rnd.nextDouble() < keep : rnd.nextDouble() < 0.3 / n)
                    if (order.indexOf(i) < order.indexOf(j)) d.addDirectedEdge(nodes.get(i), nodes.get(j));
                    else d.addDirectedEdge(nodes.get(j), nodes.get(i));
            out.add(d);
        }
        return out;
    }

    static Set<String> links(Graph g) {
        Set<String> s = new TreeSet<>();
        for (Edge e : g.getEdges()) {
            String a = e.getNode1().getName(), b = e.getNode2().getName();
            s.add(Edges.isUndirectedEdge(e) ? (a.compareTo(b) < 0 ? a + "--" + b : b + "--" + a)
                    : Edges.getDirectedEdgeTail(e) + "->" + Edges.getDirectedEdgeHead(e));
        }
        return s;
    }

    /** Checks the whole sweep; returns the number of steps. */
    static int check(List<Dag> dags) throws Exception {
        MinCutTreeWidthUnion original = new MinCutTreeWidthUnion(dags, MAX_H, 0, Double.POSITIVE_INFINITY);
        Method build = method("constructConditionedGraph"), flow = method("fordFulkerson"), min = method("findMinCut");
        McbncSweep sweep = new McbncSweep(dags, original.fusionUnion, MAX_H);
        assertEquals(links(GraphTransforms.dagToCpdag(new EdgeListGraph(original.fusionUnion))), links(sweep.cpdag()));
        List<Node> nodes = sweep.nodes();
        List<Dag> inputs = current(sweep, dags.size());
        int steps = 0;
        while (sweep.edges() > 0) {
            Graph g = sweep.cpdag();
            int best = Integer.MAX_VALUE;
            for (Edge e : g.getEdges()) {
                List<Node[]> ends = new ArrayList<>();
                if (Edges.isUndirectedEdge(e)) {
                    ends.add(new Node[]{e.getNode1(), e.getNode2()});
                    ends.add(new Node[]{e.getNode2(), e.getNode1()});
                } else ends.add(new Node[]{Edges.getDirectedEdgeTail(e), Edges.getDirectedEdgeHead(e)});
                for (Node[] p : ends) {
                    List<Node> na = new ArrayList<>(GESThread.findNaYX(p[0], p[1], g));
                    assertTrue(na.size() <= MAX_H, "the check needs every subset");
                    for (int mask = 0; mask < 1 << na.size(); mask++) {
                        Set<Node> rest = new HashSet<>();
                        for (int b = 0; b < na.size(); b++) if ((mask >> b & 1) == 0) rest.add(na.get(b));
                        if (!GraphUtils.isClique(rest, g)) continue;
                        rest.addAll(g.getParents(p[1]));
                        rest.remove(p[0]);
                        int c = 0;
                        for (Dag d : inputs) c += cut(original, build, flow, min, d, p[0], p[1], rest).size();
                        best = Math.min(best, c);
                    }
                }
            }
            assertTrue(sweep.step());
            steps++;
            assertEquals(best, sweep.lastCost, "cost of the best deletion");

            // The deletion on the graph and on the inputs, done by the original code
            Node x = nodes.get(sweep.lastX), y = nodes.get(sweep.lastY);
            Set<Node> h = new HashSet<>();
            for (int v = 0; v < nodes.size(); v++) if ((sweep.lastH[v >>> 6] >>> v & 1) != 0) h.add(nodes.get(v));
            Set<Node> cond = new HashSet<>(GESThread.findNaYX(x, y, g));
            cond.removeAll(h);
            cond.addAll(g.getParents(y));
            cond.remove(x);
            GESThread.delete(x, y, h, g);
            GESThread.rebuildPattern(g);
            assertEquals(links(g), links(sweep.cpdag()));
            assertEquals(links(g), links(GraphTransforms.dagToCpdag(new EdgeListGraph(consensusBN.PdagExtension.toDag(g)))));
            for (Dag d : inputs) for (Node[] a : cut(original, build, flow, min, d, x, y, cond)) {
                d.removeEdge(a[0], a[1]);
                d.removeEdge(a[1], a[0]);
            }
            List<Dag> after = current(sweep, dags.size());
            for (int i = 0; i < inputs.size(); i++) assertEquals(links(inputs.get(i)), links(after.get(i)));
        }
        return steps;
    }

    private static Method method(String name) {
        for (Method m : MinCutTreeWidthUnion.class.getDeclaredMethods())
            if (m.getName().equals(name)) { m.setAccessible(true); return m; }
        throw new IllegalStateException(name);
    }

    @SuppressWarnings("unchecked")
    private static List<Node[]> cut(MinCutTreeWidthUnion o, Method build, Method flow, Method min, Dag d, Node x, Node y, Set<Node> cond) throws Exception {
        Object aux = build.invoke(o, d, y, x, new LinkedList<>(cond));
        Object residual = flow.invoke(o, aux, y, x);
        List<Node[]> out = new ArrayList<>();
        for (Object e : (Set<Object>) min.invoke(o, residual, y)) {
            java.lang.reflect.Field f = e.getClass().getDeclaredField("from"), t = e.getClass().getDeclaredField("to");
            f.setAccessible(true);
            t.setAccessible(true);
            out.add(new Node[]{(Node) f.get(e), (Node) t.get(e)});
        }
        return out;
    }

    private static List<Dag> current(McbncSweep s, int r) {
        List<Dag> out = new ArrayList<>();
        for (int i = 0; i < r; i++) {
            Dag d = new Dag(s.nodes());
            long[][] p = s.inputParents(i);
            for (int v = 0; v < p.length; v++) for (int u = 0; u < p.length; u++)
                if ((p[v][u >>> 6] >>> u & 1) != 0) d.addDirectedEdge(s.nodes().get(u), s.nodes().get(v));
            out.add(d);
        }
        return out;
    }

    @Test
    void sameStepsAsTheOriginalOperators() throws Exception {
        int steps = 0;
        for (int seed = 0; seed < 12; seed++) steps += check(randomInputs(7 + seed % 4, 3 + seed % 3, 0.8, seed));
        assertTrue(steps > 100, "too few steps checked: " + steps);
    }
}
