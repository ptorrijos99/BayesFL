package consensusBN.greedy;

import edu.cmu.tetrad.graph.Dag;
import edu.cmu.tetrad.graph.Edges;
import edu.cmu.tetrad.graph.Node;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.*;

/**
 * Turns client DAGs learned elsewhere, one line per client, into the caches the
 * experiments read. The nodes are the variables of the data, in the order of its
 * file, so a variable left out of the search is an isolated node.
 *
 * Usage: ArcsToCache <list>, with one line per network: <net> <size,size,...>
 */
public class ArcsToCache {

    public static void main(String[] args) throws Exception {
        for (String line : Files.readAllLines(new File(args[0]).toPath())) {
            String net = line.split(" ")[0];
            List<Node> nodes = BuildAltCache.read(net, 0, 0).getVariables();
            for (String n : line.split(" ")[1].split(",")) {
                Map<Integer, Dag> dags = new HashMap<>();
                int edges = 0;
                for (Map.Entry<Integer, String[]> e : read(new File("./results/Arcs-n" + n + "/" + net + ".txt")).entrySet()) {
                    Dag d = dag(nodes, e.getValue()[4]);
                    dags.put(e.getKey(), d);
                    edges += d.getNumEdges();
                }
                File cache = new File("./results/Cache-n" + n + "/cachedDAGs-" + net + ".ser");
                cache.getParentFile().mkdirs();
                BuildGesCache.save(cache, dags);
                System.out.printf(Locale.US, "%s n=%s: %d clients, %.1f edges%n", net, n, dags.size(), edges / (double) dags.size());
            }
        }
    }

    /** Lines of the file by their number; the fields are number, seconds, constant variables, score and arcs. */
    static Map<Integer, String[]> read(File f) throws IOException {
        Map<Integer, String[]> m = new TreeMap<>();
        for (String l : Files.readAllLines(f.toPath())) {
            String[] x = l.split("\t", -1);
            if (x.length != 5) throw new IOException("bad line in " + f + ": " + l);
            m.put(Integer.parseInt(x[0]), x);
        }
        return m;
    }

    static Dag dag(List<? extends Node> nodes, String arcs) {
        Map<String, Node> byName = new HashMap<>();
        for (Node v : nodes) byName.put(v.getName(), v);
        Dag d = new Dag(new ArrayList<Node>(nodes));
        if (arcs.isEmpty()) return d;
        for (String a : arcs.split(";")) {
            String[] x = a.split(">");
            Node u = byName.get(x[0]), v = byName.get(x[1]);
            if (x.length != 2 || u == null || v == null) throw new IllegalStateException("unknown arc " + a);
            if (!d.addEdge(Edges.directedEdge(u, v))) throw new IllegalStateException("arc not added " + a);
        }
        return d;
    }
}
