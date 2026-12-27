package org.albacete.simd.utils;

import edu.cmu.tetrad.graph.*;
import org.junit.jupiter.api.Test;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/** Utils.pdagToDag has to return a DAG of the class of the CPDAG it receives, with all its edges. */
class PdagToDagTest {

    private static Set<String> links(Graph g) {
        Set<String> s = new TreeSet<>();
        for (Edge e : g.getEdges()) {
            String a = e.getNode1().getName(), b = e.getNode2().getName();
            if (Edges.isUndirectedEdge(e)) s.add(a.compareTo(b) < 0 ? a + " - " + b : b + " - " + a);
            else s.add(Edges.getDirectedEdgeTail(e).getName() + " > " + Edges.getDirectedEdgeHead(e).getName());
        }
        return s;
    }

    private static void check(Dag dag) {
        Graph cpdag = GraphTransforms.dagToCpdag(new EdgeListGraph(dag));
        Graph g = new EdgeListGraph(cpdag);
        Utils.pdagToDag(g);
        assertEquals(dag.getNumEdges(), g.getNumEdges());
        for (Edge e : g.getEdges()) assertTrue(e.isDirected());
        assertEquals(links(cpdag), links(GraphTransforms.dagToCpdag(new EdgeListGraph(new Dag(g)))));
    }

    private static Dag dag(int n, int[]... arcs) {
        List<Node> v = new ArrayList<>();
        for (int i = 0; i < n; i++) v.add(new GraphNode("V" + i));
        Dag d = new Dag(v);
        for (int[] a : arcs) d.addDirectedEdge(v.get(a[0]), v.get(a[1]));
        return d;
    }

    /** V2 - V3 is undirected and its ends share two parents that are not adjacent. */
    @Test
    void keepsACoveredEdgeWithNonAdjacentParents() {
        check(dag(4, new int[]{0, 2}, new int[]{1, 2}, new int[]{0, 3}, new int[]{1, 3}, new int[]{2, 3}));
    }

    @Test
    void staysInTheClassOfRandomDags() {
        Random rnd = new Random(0);
        for (int t = 0; t < 400; t++) {
            int n = 5 + t % 12;
            double p = 0.15 + 0.7 * rnd.nextDouble();
            List<int[]> arcs = new ArrayList<>();
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (rnd.nextDouble() < p) arcs.add(new int[]{i, j});
            check(dag(n, arcs.toArray(new int[0][])));
        }
    }

    /** A chordless undirected cycle of four nodes has no extension: its edges are kept and no cycle appears. */
    @Test
    void neverDropsAnEdge() {
        List<Node> v = List.of(new GraphNode("A"), new GraphNode("B"), new GraphNode("C"), new GraphNode("D"));
        Graph g = new EdgeListGraph(v);
        for (int i = 0; i < 4; i++) g.addUndirectedEdge(v.get(i), v.get((i + 1) % 4));
        Utils.pdagToDag(g);
        assertEquals(4, new Dag(g).getNumEdges());
        assertFalse(g.paths().existsDirectedCycle());
    }
}
