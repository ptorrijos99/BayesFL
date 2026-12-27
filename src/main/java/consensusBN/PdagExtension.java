package consensusBN;

import edu.cmu.tetrad.graph.*;

import java.util.*;

/**
 * Consistent extension of a PDAG (Dor and Tarsi, 1992): repeatedly takes a node without children whose
 * undirected neighbours are adjacent to all its other adjacent nodes, orients those links into it and drops it.
 * Unlike Utils.pdagToDag it does not ask the parents to be adjacent to each other, compares the nodes by name
 * (a fused graph mixes the node objects of its inputs), and fails instead of losing edges.
 */
public final class PdagExtension {

    private PdagExtension() {
    }

    public static Dag toDag(Graph pdag) {
        List<Node> nodes = pdag.getNodes();
        int n = nodes.size();
        Map<String, Integer> index = new HashMap<>();
        for (int i = 0; i < n; i++) index.put(nodes.get(i).getName(), i);

        List<Set<Integer>> adjacent = new ArrayList<>(), undirected = new ArrayList<>();
        int[] children = new int[n];
        for (int i = 0; i < n; i++) {
            adjacent.add(new TreeSet<>());
            undirected.add(new TreeSet<>());
        }
        Dag dag = new Dag(nodes);
        for (Edge e : pdag.getEdges()) {
            int a = index.get(e.getNode1().getName()), b = index.get(e.getNode2().getName());
            adjacent.get(a).add(b);
            adjacent.get(b).add(a);
            if (Edges.isUndirectedEdge(e)) {
                undirected.get(a).add(b);
                undirected.get(b).add(a);
            } else {
                int tail = index.get(Edges.getDirectedEdgeTail(e).getName());
                children[tail]++;
                dag.addDirectedEdge(nodes.get(tail), nodes.get(tail == a ? b : a));
            }
        }

        // Directed parents of each node, to update the number of children when it is dropped
        List<Set<Integer>> directedParents = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            Set<Integer> s = new TreeSet<>();
            for (Node p : dag.getParents(nodes.get(i))) s.add(index.get(p.getName()));
            directedParents.add(s);
        }

        TreeSet<Integer> left = new TreeSet<>();
        for (int i = 0; i < n; i++) left.add(i);
        while (!left.isEmpty()) {
            int sink = -1;
            for (int x : left) {
                if (children[x] == 0 && isSink(x, adjacent, undirected)) {
                    sink = x;
                    break;
                }
            }
            if (sink < 0) throw new IllegalArgumentException("The PDAG has no consistent extension");
            for (int u : undirected.get(sink)) {
                dag.addDirectedEdge(nodes.get(u), nodes.get(sink));
                undirected.get(u).remove(sink);
            }
            for (int p : directedParents.get(sink)) children[p]--;
            for (int v : adjacent.get(sink)) adjacent.get(v).remove(sink);
            left.remove(sink);
        }
        return dag;
    }

    private static boolean isSink(int x, List<Set<Integer>> adjacent, List<Set<Integer>> undirected) {
        for (int u : undirected.get(x)) {
            for (int v : adjacent.get(x)) {
                if (v != u && !adjacent.get(u).contains(v)) return false;
            }
        }
        return true;
    }
}
