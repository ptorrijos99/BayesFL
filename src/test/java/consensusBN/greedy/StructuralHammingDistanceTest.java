package consensusBN.greedy;

import edu.cmu.tetrad.graph.*;
import org.albacete.simd.utils.Utils;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** SHD between CPDAGs as in Tsamardinos et al. (2006), Algorithm 4: one unit per pair that differs. */
class StructuralHammingDistanceTest {

    private static List<Node> nodes(int n) {
        List<Node> out = new ArrayList<>();
        for (int i = 0; i < n; i++) out.add(new GraphNode("X" + i));
        return out;
    }

    /** State of the pair (a, b): 0 absent, 1 undirected, 2 a->b, 3 b->a. */
    private static void set(Graph g, Node a, Node b, int state) {
        if (state == 1) g.addUndirectedEdge(a, b);
        if (state == 2) g.addDirectedEdge(a, b);
        if (state == 3) g.addDirectedEdge(b, a);
    }

    @Test
    void everyDifferingPairCostsOne() {
        for (int s = 0; s < 4; s++) {
            for (int t = 0; t < 4; t++) {
                List<Node> v = nodes(2);
                Graph g = new EdgeListGraph(v), h = new EdgeListGraph(v);
                set(g, v.get(0), v.get(1), s);
                // the undirected edge of h is stored with its endpoints swapped
                if (t == 1) set(h, v.get(1), v.get(0), 1); else set(h, v.get(0), v.get(1), t);
                assertEquals(s == t ? 0 : 1, Utils.SHDundir(g, h), "states " + s + " and " + t);
            }
        }
    }

    @Test
    void countsMatchTheDirectComparison() {
        Random rnd = new Random(7);
        for (int trial = 0; trial < 200; trial++) {
            int n = 3 + rnd.nextInt(8), r = 1 + rnd.nextInt(6);
            List<Node> v = nodes(n);
            List<Graph> in = new ArrayList<>();
            for (int i = 0; i < r; i++) in.add(cpdag(v, rnd));
            Graph c = cpdag(v, rnd);
            int sum = 0;
            for (Graph x : in) {
                sum += Utils.SHDundir(c, x);
                assertEquals(Utils.SHDundir(c, x), Utils.SHDundir(x, c));
            }
            assertEquals(sum, new CpdagShdCounts(in).total(c));
        }
    }

    private static Graph cpdag(List<Node> v, Random rnd) {
        int max = v.size() * (v.size() - 1) / 2;
        return GraphTransforms.dagToCpdag(new EdgeListGraph(JournalRun.randomDag(v, rnd.nextInt(max + 1), rnd)));
    }
}
