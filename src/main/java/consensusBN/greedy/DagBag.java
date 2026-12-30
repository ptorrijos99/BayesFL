package consensusBN.greedy;

import edu.cmu.tetrad.graph.*;

import java.util.*;

/**
 * Aggregation step of DAGBag (Wang and Peng, 2014, Table 4): the DAG of minimum mean distance to the
 * inputs under their generalised structural Hamming distance between DAGs, where an arc missing or in
 * excess costs 1 and a reversed one costs alpha. The mean distance is a sum over arcs, and adding e
 * changes it by 1 - 2 gp(e), with gp(e) = p(e) + (1 - alpha / 2) p(e*) for e* the reverse of e and p the
 * frequency in the inputs. Arcs with gp above 1/2 are added by decreasing gp unless they close a cycle.
 * Ties, which the paper leaves open, go to the arc with the higher own frequency.
 */
public class DagBag {

    public static Dag build(PairWeights w, double alpha) {
        int n = w.n(), r = w.r();
        List<int[]> arcs = new ArrayList<>();
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (i != j && 2 * votes(w, i, j, alpha) > r + 1e-9) arcs.add(new int[]{i, j});
        arcs.sort((p, q) -> {
            int c = Double.compare(votes(w, q[0], q[1], alpha), votes(w, p[0], p[1], alpha));
            return c != 0 ? c : Integer.compare(w.countDir(q[0], q[1]), w.countDir(p[0], p[1]));
        });
        Dag out = new Dag(w.nodes());
        for (int[] a : arcs) {
            Node x = w.nodes().get(a[0]), y = w.nodes().get(a[1]);
            if (out.isAdjacentTo(x, y) || out.paths().existsDirectedPath(y, x)) continue;
            out.addEdge(Edges.directedEdge(x, y));
        }
        return out;
    }

    private static double votes(PairWeights w, int a, int b, double alpha) {
        return w.countDir(a, b) + (1 - alpha / 2) * w.countDir(b, a);
    }
}
