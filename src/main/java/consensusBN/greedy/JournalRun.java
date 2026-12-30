package consensusBN.greedy;

import consensusBN.FastFusion;
import consensusBN.FastFusionSimilarity;
import edu.cmu.tetrad.graph.*;
import org.albacete.simd.utils.Utils;

import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.*;

/**
 * The experiment behind the journal tables: one network, one sample size, one r,
 * one group of methods, every disjoint replicate, long format.
 *
 * Earlier probes each wrote their own wide CSV with their own subset of methods
 * and metrics, which is how the master table ended up without baselines and the
 * variance runs without SHD. This harness writes every method with every metric
 * in one schema, so the paper's tables are a group-by and nothing is stitched.
 *
 * Replicates are DISJOINT client subsets (clients rep*r .. rep*r+r-1), i.e.
 * independent draws of the federation rather than resamples of one.
 *
 * Methods are split into groups so the slow baselines can be capped externally
 * with `timeout` without losing the fast rows of the same cell:
 *   fast     client-mean, medoid, G+, majArb, majMCS, MMG, HC-empty, HC-gplus, best-of-two
 *   mcbnc    MCBNC as published (CPDAG sweep down to the empty graph), selected under both protocols
 *   refs     the empty graph and DAGBag
 *   greedyEa Greedy-Ea under the analogous protocol (treewidth sweep, selected by the inputs)
 *   forward  the G+-free subset of `fast`, for networks where G+ is unaffordable
 *
 * Every selection among candidates uses distance to the INPUTS only; the gold
 * standard is read after the fact, for evaluation.
 *
 * Usage: JournalRun <cacheDir> <net> <r> <group> <outCsv> [maxReps]
 */
public class JournalRun {

    static final String HEADER = "sampleSize,net,source,n,r,rep,noiseSkel,smhdLB,skelOpt,method,param,"
            + "edges,tw,smhdInputs,skelInputs,smhdGold,skelGold,shdGold,time";

    public static void main(String[] args) throws Exception {
        String dir = args[0], net = args[1];
        int r = Integer.parseInt(args[2]);
        String group = args[3], outPath = args[4];
        int maxReps = args.length > 5 ? Integer.parseInt(args[5]) : Integer.MAX_VALUE;
        System.setProperty("cacheDir", dir);
        String tag = CacheDir.tag();

        Map<Integer, Dag> cached = CacheDir.read(net);
        int reps = Math.min(maxReps, cached.size() / r);
        if (reps == 0) { System.out.println("cache-too-small " + net + " " + cached.size()); return; }

        File outFile = new File(outPath);
        outFile.getParentFile().mkdirs();
        boolean fresh = !outFile.exists();
        PrintWriter out = new PrintWriter(new FileWriter(outFile, true));
        if (fresh) out.println(group.equals("ll") ? LikelihoodEval.HEADER : HEADER);

        // Every returned graph is stored next to the rows, so that another distance needs no new run
        PrintWriter arcs = new PrintWriter(new java.util.zip.GZIPOutputStream(
                new FileOutputStream(outPath.replace(".csv", "") + ".graphs.gz"), 512, true), true);

        double warm = Double.parseDouble(System.getProperty("warmup", "0"));
        if (warm > 0) warmUp(group, tag, warm);

        for (int rep = Integer.getInteger("repFrom", 0); rep < reps; rep++) {
            List<Dag> dags = new ArrayList<>();
            for (int i = rep * r; i < (rep + 1) * r; i++) {
                Dag d = cached.get(i);
                if (d == null) break;
                dags.add(d);
            }
            if (dags.size() < r) break;

            long tw0 = System.currentTimeMillis();
            PairWeights w = new PairWeights(dags);
            double wTime = (System.currentTimeMillis() - tw0) / 1000.0;
            Dag gold = GoldStandard.loadAlignedTo(net, w.nodes());
            Graph goldCpdag = cpdag(gold);

            String prefix = prefix(tag, net, w, r, rep);
            final int currentRep = rep;
            Row row = (method, param, g, time) -> {
                out.println(prefix + "," + method + "," + param + "," + metrics(w, g, gold, goldCpdag, time));
                out.flush();
                store(arcs, r, currentRep, method, param, g);
            };

            runGroup(group, dags, w, gold, goldCpdag, prefix, out, arcs, row, wTime, net, r, rep, tag);
            System.out.printf("%s %s r=%d rep %d/%d %s done%n", tag, net, r, rep + 1, reps, group);
        }
        out.close();
        arcs.close();
    }

    private static void runGroup(String group, List<Dag> dags, PairWeights w, Dag gold, Graph goldCpdag, String prefix,
                                 PrintWriter out, PrintWriter arcs, Row row, double wTime, String net, int r, int rep,
                                 String tag) throws Exception {
        switch (group) {
            case "fast", "forward" -> runFast(dags, w, gold, goldCpdag, prefix, out, row, wTime,
                    group.equals("fast"));
            case "variants" -> runVariants(dags, w, row, wTime);
            case "variants2" -> runVariants2(dags, w, row, wTime);
            case "budget" -> runBudget(dags, w, row, wTime);
            case "classvariants" -> runClassVariants(dags, w, row, wTime);
            case "tw1" -> runTw1(dags, w, row, wTime);
            case "shdsel" -> runShdSelection(dags, w, row, wTime);
            case "shdclass" -> runShdClass(dags, w, row, wTime);
            case "traj" -> runTrajectory(dags, w, row, wTime);
            case "mcbnc" -> runMcbnc(dags, w, row);
            case "greedyEa" -> runGreedyEa(dags, w, row);
            case "mcbudget" -> runMcbncBudget(dags, w, row);
            case "gplus" -> runUnion(dags, w, row, net, r, rep, tag);
            case "phcg" -> runPhcFromUnion(dags, w, row, wTime, net, r, rep, tag);
            case "mcg" -> runMcbncFromUnion(dags, w, row, net, r, rep, tag);
            case "revision" -> runRevision(dags, w, gold, goldCpdag, row, wTime);
            case "avgstart" -> runAvgStart(dags, w, row, wTime);
            case "avgnet" -> {
                AveragedNetwork an = new AveragedNetwork();
                long t = System.currentTimeMillis();
                Dag avg = an.build(w);
                row.emit("avgNet", String.format(Locale.US, "%.2f", an.threshold), avg,
                        wTime + (System.currentTimeMillis() - t) / 1000.0);
            }
            case "refs" -> runReferences(w, row, wTime);
            case "revtraj" -> runRevisionTrajectory(dags, w, row, wTime);
            case "budget2" -> runBudgetSel(dags, w, row, wTime, false);
            case "budget2p" -> runBudgetSel(dags, w, row, wTime, true);
            case "central" -> runCentral(w, row, net, r, rep, Integer.parseInt(tag));
            case "budgetavg" -> runBudgetAvg(dags, w, row, wTime);
            case "avgtraj" -> runAvgTraj(dags, w, row, wTime);
            case "compelled" -> runCompelled(dags, w, row, wTime);
            case "corrupt", "corruptmc" -> runCorrupt(dags, gold, goldCpdag, out, arcs, tag, net, r, rep,
                    group.equals("corruptmc"));
            case "ll" -> LikelihoodEval.run(dags, w, out, prefix, net, r, rep, Integer.parseInt(tag), wTime);
            default -> throw new IllegalArgumentException("unknown group " + group);
        }
    }

    /**
     * Runs the group on the first replicate of a small network, with no output, for the given seconds: the
     * methods are compared once the JVM has compiled them. Off unless -Dwarmup=seconds is given.
     */
    private static void warmUp(String group, String tag, double seconds) throws Exception {
        String net = "child";
        Map<Integer, Dag> cached = CacheDir.read(net);
        List<Dag> dags = new ArrayList<>();
        for (int i = 0; i < 10; i++) dags.add(cached.get(i));
        PairWeights w = new PairWeights(dags);
        Dag gold = GoldStandard.loadAlignedTo(net, w.nodes());
        Graph goldCpdag = cpdag(gold);
        PrintWriter none = new PrintWriter(java.io.Writer.nullWriter());
        long start = System.nanoTime();
        while ((System.nanoTime() - start) / 1e9 < seconds)
            runGroup(group, dags, new PairWeights(dags), gold, goldCpdag, "", none, none, (m, p, g, t) -> { }, 0, net, 10, 0, tag);
    }

    /** One line per graph: r, replicate, method, param and the arcs as tail>head joined by ';'. */
    static void store(PrintWriter arcs, int r, int rep, String method, String param, Dag g) {
        StringJoiner j = new StringJoiner(";");
        for (Edge e : g.getEdges())
            j.add(Edges.getDirectedEdgeTail(e).getName() + ">" + Edges.getDirectedEdgeHead(e).getName());
        arcs.println(String.join("\t", String.valueOf(r), String.valueOf(rep), method, param, j.toString()));
    }

    interface Row { void emit(String method, String param, Dag g, double time); }

    /** The cell columns of a row: sample size, network, size, r, replicate, noise index and bounds. */
    static String prefix(String tag, String net, PairWeights w, int r, int rep) {
        int supported = w.supportedPairs().size(), maj = 0;
        for (int i = 0; i < w.n(); i++)
            for (int j = i + 1; j < w.n(); j++)
                if (2 * w.countSkel(i, j) > r) maj++;
        double noise = supported == 0 ? 0 : 1.0 - maj / (double) supported;
        return String.format(Locale.US, "%s,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f",
                tag, net, net.startsWith("bnrep_") ? "bnRep" : "bnlearn", w.n(), r, rep,
                noise, w.smhdLowerBound(), w.skeletonOptimum());
    }

    static String metrics(PairWeights w, Dag g, Dag gold, Graph goldCpdag, double time) {
        double smhdIn = w.smhdOf(w.objectiveOfMoral(Utils.moralize(g)));
        double skelIn = w.skelOf(w.objectiveOfSkeleton(g));
        int shd = Utils.SHDundir(cpdag(g), goldCpdag);
        return String.format(Locale.US, "%d,%d,%.4f,%.4f,%d,%d,%d,%.4f",
                g.getNumEdges(), Utils.getTreeWidth(g), smhdIn, skelIn,
                Utils.SMHD(g, gold), Utils.SMHDwithoutMoralize(g, gold), shd, time);
    }

    static void runFast(List<Dag> dags, PairWeights w, Dag gold, Graph goldCpdag, String prefix,
                        PrintWriter out, Row row, double wTime, boolean withGplus) {
        // The average client, metric by metric: the reference every consensus has
        // to beat to be worth computing.
        double[] acc = new double[8];
        for (Dag d : dags) {
            String[] m = metrics(w, d, gold, goldCpdag, 0).split(",");
            for (int k = 0; k < 8; k++) acc[k] += Double.parseDouble(m[k]);
        }
        StringBuilder sb = new StringBuilder();
        for (int k = 0; k < 8; k++) sb.append(k == 0 ? "" : ",").append(String.format(Locale.US, "%.4f", acc[k] / dags.size()));
        out.println(prefix + ",clientMean,-," + sb);
        out.flush();

        // Medoid: the client closest to the others. The data-free way to "just pick
        // one client", which is the obvious alternative to fusing at all.
        long t = System.currentTimeMillis();
        Dag medoid = medoidMoral(w, dags);
        row.emit("medoid", "-", medoid, wTime + (System.currentTimeMillis() - t) / 1000.0);

        t = System.currentTimeMillis();
        Dag arb = w.majoritySkeletonDag();
        row.emit("majArb", "-", arb, wTime + (System.currentTimeMillis() - t) / 1000.0);

        t = System.currentTimeMillis();
        Dag mcs = OrientationChooser.majoritySkeletonOriented(w);
        row.emit("majMCS", "-", mcs, wTime + (System.currentTimeMillis() - t) / 1000.0);

        MajorityGreedy m = new MajorityGreedy(dags);
        m.fastCandidateUpdate = true;
        t = System.currentTimeMillis();
        Dag mmg = m.search(TreewidthBudget.unbounded());
        row.emit("MMG", "-", mmg, wTime + (System.currentTimeMillis() - t) / 1000.0);

        // The hill climbs use the moral objective with the skeleton as a pure
        // tie-breaker (skelWeight < 1/r). The "-moral" rows are the ablation
        // without it, which keeps every arc between co-parents it starts with.
        double lex = 1.0 / (2 * w.r());
        Map<String, Dag> hc = new LinkedHashMap<>();
        Map<String, Double> hcTime = new LinkedHashMap<>();

        hcTime.put("HC-empty", climb(w, new Dag(w.nodes()), lex, row, "HC-empty", wTime, hc));
        climb(w, new Dag(w.nodes()), 0.0, row, "HC-empty-moral", wTime, null);
        hcTime.put("HC-maj", climb(w, OrientationChooser.majoritySkeletonOriented(w), lex, row, "HC-maj", wTime, hc));
        emitBest(w, row, "HC-best-free", hc, hcTime, wTime);

        // Ablation of the orientation tie-break: equal-gain moves in their arbitrary order.
        Map<String, Dag> hcNoDir = new LinkedHashMap<>();
        Map<String, Double> hcNoDirTime = new LinkedHashMap<>();
        hcNoDirTime.put("HC-empty", climb(w, new Dag(w.nodes()), lex, row, "HC-empty-nodir", wTime, hcNoDir, false));
        hcNoDirTime.put("HC-maj", climb(w, OrientationChooser.majoritySkeletonOriented(w), lex, row, "HC-maj-nodir", wTime, hcNoDir, false));
        emitBest(w, row, "HC-best-free-nodir", hcNoDir, hcNoDirTime, wTime);

        if (!withGplus) return;

        t = System.currentTimeMillis();
        Dag gp = unionOf(dags);
        double tGp = (System.currentTimeMillis() - t) / 1000.0;
        row.emit("G+", "-", gp, tGp);

        hcTime.put("HC-gplus", climb(w, new Dag(gp), lex, row, "HC-gplus", wTime + tGp, hc));
        climb(w, new Dag(gp), 0.0, row, "HC-gplus-moral", wTime + tGp, null);
        emitBest(w, row, "HC-best", hc, hcTime, wTime);
    }

    /** Hill-climbs from start, emits the row, returns the time charged. */
    static double climb(PairWeights w, Dag start, double skelWeight, Row row, String name,
                        double overhead, Map<String, Dag> keep) {
        return climb(w, start, skelWeight, row, name, overhead, keep, true);
    }

    static double climb(PairWeights w, Dag start, double skelWeight, Row row, String name,
                        double overhead, Map<String, Dag> keep, boolean dirTieBreak) {
        StructuralHillClimb s = new StructuralHillClimb(w);
        s.skelWeight = skelWeight;
        s.dirTieBreak = dirTieBreak;
        long t = System.currentTimeMillis();
        Dag g = s.search(start, TreewidthBudget.unbounded());
        double time = overhead + (System.currentTimeMillis() - t) / 1000.0;
        row.emit(name, "-", g, time);
        if (keep != null) keep.put(name, g);
        return time;
    }

    /**
     * Runs every start and keeps the output closest to the inputs, the same
     * data-free rule MCBNC uses for theta. Charged for all the starts it ran;
     * the shared pair-weight time is counted once.
     */
    static Object[] emitBest(PairWeights w, Row row, String name, Map<String, Dag> hc, Map<String, Double> times,
                             double wTime) {
        String bestK = null; double bestV = Double.POSITIVE_INFINITY;
        for (Map.Entry<String, Dag> e : hc.entrySet()) {
            double v = w.smhdOf(w.objectiveOfMoral(Utils.moralize(e.getValue())))
                    + w.skelOf(w.objectiveOfSkeleton(e.getValue())) * 1e-6;
            if (v < bestV) { bestV = v; bestK = e.getKey(); }
        }
        double total = -wTime * (times.size() - 1);
        for (double x : times.values()) total += x;
        row.emit(name, bestK, hc.get(bestK), total);
        return new Object[]{bestK, hc.get(bestK), total};
    }

    /** The criterion of the moral protocol: D_M, and D_S among equals. */
    static java.util.function.ToDoubleFunction<Dag> moralCriterion(PairWeights w) {
        return g -> w.smhdOf(w.objectiveOfMoral(Utils.moralize(g))) + w.skelOf(w.objectiveOfSkeleton(g)) * 1e-6;
    }

    /**
     * The averaged network at every cut k = 0..r-1 (pairs with more than k adjacent inputs), within a maximum
     * clique size (0 for none): the cut with the lowest criterion, as {k, graph, value, seconds}.
     */
    static Object[] bestCut(PairWeights w, int maxClique, java.util.function.ToDoubleFunction<Dag> crit) {
        long t = System.nanoTime();
        Dag best = null;
        double value = Double.POSITIVE_INFINITY;
        int at = -1;
        for (int k = 0; k < w.r(); k++) {
            Dag g = new AveragedNetwork().build(w, k, maxClique == 0 ? TreewidthBudget.unbounded() : new TreewidthBudget(maxClique));
            double v = crit.applyAsDouble(g);
            if (v < value) { value = v; best = g; at = k; }
        }
        return new Object[]{at, best, value, (System.nanoTime() - t) / 1e9};
    }

    /**
     * PHC-Sel as reported: the output of the climbs (phc) and the averaged networks of every cut are candidates
     * of the same selection, by distance to the inputs. The climbs win ties. A null param stands for the
     * origin of the returned graph.
     */
    static void emitWithCuts(PairWeights w, Row row, String name, String param, String start, Dag phc, double time,
                             int maxClique, java.util.function.ToDoubleFunction<Dag> crit) {
        Object[] cut = bestCut(w, maxClique, crit);
        boolean fromCut = (Double) cut[2] < crit.applyAsDouble(phc) - 1e-9;
        row.emit(name, param != null ? param : fromCut ? "cut" + cut[0] : start, fromCut ? (Dag) cut[1] : phc,
                time + (Double) cut[3]);
    }

    /** Objective ablation: moral only, moral with a skeleton tie-break, and their sum. */
    static void runVariants(List<Dag> dags, PairWeights w, Row row, double wTime) {
        Dag gp = unionOf(dags);
        double[] lambdas = {0.0, 1.0 / (2 * w.r()), 0.5, 1.0};
        String[] names = {"moral", "lex", "half", "sum"};
        for (int k = 0; k < lambdas.length; k++) {
            for (String start : new String[]{"empty", "gplus"}) {
                StructuralHillClimb hc = new StructuralHillClimb(w);
                hc.skelWeight = lambdas[k];
                long t = System.currentTimeMillis();
                Dag g = hc.search(start.equals("empty") ? new Dag(w.nodes()) : new Dag(gp), TreewidthBudget.unbounded());
                row.emit("HC-" + start + "-" + names[k], "-", g, wTime + (System.currentTimeMillis() - t) / 1000.0);
            }
        }
        // Skeleton fixed at the majority graph, orientation searched on the moral objective.
        StructuralHillClimb hc = new StructuralHillClimb(w);
        hc.fixedSkeleton = true;
        long t = System.currentTimeMillis();
        Dag g = hc.search(OrientationChooser.majoritySkeletonOriented(w), TreewidthBudget.unbounded());
        row.emit("majOrient", "-", g, wTime + (System.currentTimeMillis() - t) / 1000.0);
    }

    /**
     * A third starting point that needs no G+: the majority skeleton, oriented
     * by MCS. It is the exact skeleton optimum, costs O(r n^2), and sits much
     * closer to a good consensus than the empty graph does.
     */
    static void runVariants2(List<Dag> dags, PairWeights w, Row row, double wTime) {
        double[] lambdas = {0.0, 1.0 / (2 * w.r()), 0.5, 1.0};
        String[] names = {"moral", "lex", "half", "sum"};
        for (int k = 0; k < lambdas.length; k++) {
            StructuralHillClimb hc = new StructuralHillClimb(w);
            hc.skelWeight = lambdas[k];
            long t = System.currentTimeMillis();
            Dag g = hc.search(OrientationChooser.majoritySkeletonOriented(w), TreewidthBudget.unbounded());
            row.emit("HC-maj-" + names[k], "-", g, wTime + (System.currentTimeMillis() - t) / 1000.0);
        }
    }

    /**
     * Hard treewidth budgets, for the question "what does tractability cost?".
     * Only methods that respect any budget from their own start take part: the
     * climb from the empty graph, MMG, and Greedy-Ea. The G+ and majority starts
     * would first need a repair step whenever they exceed the budget.
     */
    static void runBudget(List<Dag> dags, PairWeights w, Row row, double wTime) {
        int twMax = Utils.getTreeWidth(unionOf(dags));
        double lex = 1.0 / (2 * w.r());
        List<Integer> grid = new ArrayList<>();
        for (int b : new int[]{2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20}) if (b < twMax) grid.add(b);
        grid.add(twMax);
        long tu = System.currentTimeMillis();
        InputUnion in = new InputUnion(dags);
        List<Edge> arcs = in.byFrequency();
        double tIn = (System.currentTimeMillis() - tu) / 1000.0;
        for (int b : grid) {
            TreewidthBudget tb = new TreewidthBudget(b);
            StructuralHillClimb s = new StructuralHillClimb(w);
            s.skelWeight = lex;
            long t = System.currentTimeMillis();
            Dag g = s.search(new Dag(w.nodes()), tb);
            row.emit("HC-empty", "b" + b + "/" + twMax, g, wTime + (System.currentTimeMillis() - t) / 1000.0);

            MajorityGreedy m = new MajorityGreedy(dags);
            m.fastCandidateUpdate = true;
            t = System.currentTimeMillis();
            g = m.search(tb);
            row.emit("MMG", "b" + b + "/" + twMax, g, wTime + (System.currentTimeMillis() - t) / 1000.0);

            t = System.currentTimeMillis();
            g = in.greedyEa(arcs, b);
            row.emit("Greedy-Ea", "b" + b + "/" + twMax, g, tIn + (System.currentTimeMillis() - t) / 1000.0);
        }
    }

    /**
     * MCBNC under hard treewidth budgets, on the grid of runBudget. One sweep from the union to the empty
     * graph goes through every budget; for each of them the graph within it that is closest to the inputs
     * is returned. Every row is charged the whole sweep.
     */
    static void runMcbncBudget(List<Dag> dags, PairWeights w, Row row) {
        long t = System.currentTimeMillis();
        Dag union = unionOf(dags);
        int twMax = Utils.getTreeWidth(union);
        Map<Integer, Dag> best = new HashMap<>();            // by measured clique size
        Map<Integer, Double> value = new HashMap<>();
        // The width depends on how ties are broken, so it is measured on the DAG that is returned
        java.util.function.Consumer<Graph> score = c -> {
            Dag g = extension(c);
            int k = Utils.getTreeWidth(g);
            double v = w.objectiveOfMoral(Utils.moralize(g));
            if (v < value.getOrDefault(k, Double.POSITIVE_INFINITY)) { value.put(k, v); best.put(k, g); }
        };
        McbncSweep sweep = new McbncSweep(dags, union, 10);
        do score.accept(sweep.cpdag()); while (sweep.step());
        double time = (System.currentTimeMillis() - t) / 1000.0;
        List<Integer> grid = new ArrayList<>();
        for (int b : new int[]{2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20}) if (b < twMax) grid.add(b);
        grid.add(twMax);
        for (int b : grid) {
            int arg = -1;
            for (int k : value.keySet()) if (k <= b && (arg < 0 || value.get(k) < value.get(arg))) arg = k;
            row.emit("MCBNC", "b" + b + "/" + twMax, best.get(arg), time);
        }
    }

    /** The CPDAG of a DAG, on the bitsets of FastFusion: the same graph as GraphTransforms.dagToCpdag. */
    static Graph cpdag(Dag g) {
        List<Node> nodes = g.getNodes();
        int n = nodes.size(), w = FastFusionSimilarity.words(n);
        long[][] c = FastFusion.cpdag(FastFusionSimilarity.toBits(g, null), n);
        Graph out = new EdgeListGraph(nodes);
        for (int v = 0; v < n; v++)
            for (int k = 0; k < w; k++) {
                for (long m = c[0][v * w + k]; m != 0; m &= m - 1)
                    out.addDirectedEdge(nodes.get((k << 6) + Long.numberOfTrailingZeros(m)), nodes.get(v));
                for (long m = c[1][v * w + k]; m != 0; m &= m - 1) {
                    int u = (k << 6) + Long.numberOfTrailingZeros(m);
                    if (u < v) out.addUndirectedEdge(nodes.get(u), nodes.get(v));
                }
            }
        return out;
    }

    /** A DAG of the class of a CPDAG. */
    static Dag extension(Graph cpdag) {
        return consensusBN.PdagExtension.toDag(cpdag);
    }

    /**
     * Objectives built from the distance between equivalence classes (skeleton
     * plus immoralities), alone or combined with the moral one. Weights are
     * (moral, skeleton, immorality).
     */
    static void runClassVariants(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t0 = System.currentTimeMillis();
        ImmoralityWeights imm = new ImmoralityWeights(dags, w);
        double iTime = (System.currentTimeMillis() - t0) / 1000.0;
        Dag gp = unionOf(dags);
        double eps = 1.0 / (2 * w.r());
        double tiny = 1e-3 / w.r();
        String[] names = {"lex", "lexC", "class", "classM", "sum"};
        double[][] cfg = {{1, eps, 0}, {1, tiny, tiny}, {0, 1, 1}, {tiny, 1, 1}, {1, 1, 1}};
        for (int k = 0; k < names.length; k++) {
            for (String start : new String[]{"empty", "maj", "gplus"}) {
                StructuralHillClimb s = new StructuralHillClimb(w);
                s.moralWeight = cfg[k][0];
                s.skelWeight = cfg[k][1];
                s.imm = imm;
                s.immWeight = cfg[k][2];
                Dag init = switch (start) {
                    case "empty" -> new Dag(w.nodes());
                    case "maj" -> OrientationChooser.majoritySkeletonOriented(w);
                    default -> new Dag(gp);
                };
                long t = System.currentTimeMillis();
                Dag g = s.search(init, TreewidthBudget.unbounded());
                row.emit("C-" + start + "-" + names[k], "-", g, wTime + iTime + (System.currentTimeMillis() - t) / 1000.0);
            }
        }
    }

    /**
     * Treewidth one, where the optimum is known exactly (a minimum-weight
     * spanning forest on the negative moral weights, oriented as a branching),
     * against the heuristics run under the same bound (max clique size 2).
     */
    static void runTw1(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t = System.currentTimeMillis();
        Dag opt = kruskalForest(w);
        row.emit("Kruskal", "b2", opt, wTime + (System.currentTimeMillis() - t) / 1000.0);

        TreewidthBudget tb = new TreewidthBudget(2);
        StructuralHillClimb s = new StructuralHillClimb(w);
        s.skelWeight = 1.0 / (2 * w.r());
        t = System.currentTimeMillis();
        Dag g = s.search(new Dag(w.nodes()), tb);
        row.emit("HC-empty", "b2", g, wTime + (System.currentTimeMillis() - t) / 1000.0);

        MajorityGreedy m = new MajorityGreedy(dags);
        m.fastCandidateUpdate = true;
        t = System.currentTimeMillis();
        g = m.search(tb);
        row.emit("MMG", "b2", g, wTime + (System.currentTimeMillis() - t) / 1000.0);

        t = System.currentTimeMillis();
        InputUnion in = new InputUnion(dags);
        g = in.greedyEa(in.byFrequency(), 2);
        row.emit("Greedy-Ea", "b2", g, (System.currentTimeMillis() - t) / 1000.0);
    }

    /** Kruskal on the pairs of negative moral weight, each tree oriented away from a root. */
    public static Dag kruskalForest(PairWeights w) {
        int n = w.n();
        List<int[]> cand = new ArrayList<>();
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if (w.wMoral(i, j) < 0) cand.add(new int[]{i, j});
        cand.sort(Comparator.comparingDouble(p -> w.wMoral(p[0], p[1])));
        int[] parent = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;
        List<List<Integer>> adj = new ArrayList<>();
        for (int i = 0; i < n; i++) adj.add(new ArrayList<>());
        for (int[] p : cand) {
            int a = find(parent, p[0]), b = find(parent, p[1]);
            if (a == b) continue;
            parent[a] = b;
            adj.get(p[0]).add(p[1]);
            adj.get(p[1]).add(p[0]);
        }
        Dag out = new Dag(w.nodes());
        boolean[] seen = new boolean[n];
        for (int root = 0; root < n; root++) {
            if (seen[root]) continue;
            Deque<Integer> queue = new ArrayDeque<>();
            queue.add(root);
            seen[root] = true;
            while (!queue.isEmpty()) {
                int v = queue.poll();
                for (int u : adj.get(v)) {
                    if (seen[u]) continue;
                    seen[u] = true;
                    out.addEdge(Edges.directedEdge(w.nodes().get(v), w.nodes().get(u)));
                    queue.add(u);
                }
            }
        }
        return out;
    }

    static int find(int[] parent, int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }

    /**
     * Every selection redone with the criterion that matches the SHD evaluation:
     * the mean SHD between CPDAGs to the inputs, instead of the mean moral distance.
     * This answers whether the SHD results depend on selecting by SMHD. PHC-G+ has
     * no selection, so its SHD-oriented counterpart changes the objective instead:
     * skeleton plus immoralities (the decomposable part of the class distance),
     * with the moral term as a tie-breaker. Method names carry an "@shd" suffix.
     */
    static void runShdSelection(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t0 = System.currentTimeMillis();
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        double inTime = (System.currentTimeMillis() - t0) / 1000.0;
        java.util.function.ToDoubleFunction<Dag> shdIn = g -> counts.mean(cpdag(g));

        // Medoid by SHD
        long t = System.currentTimeMillis();
        Dag med = null; double best = Double.POSITIVE_INFINITY;
        for (Dag d : dags) { double v = shdIn.applyAsDouble(d); if (v < best) { best = v; med = d; } }
        row.emit("medoid@shd", "-", med, inTime + (System.currentTimeMillis() - t) / 1000.0);

        // PHC starts, selected by SHD
        double lex = 1.0 / (2 * w.r());
        Map<String, Dag> hc = new LinkedHashMap<>();
        Map<String, Double> hcTime = new LinkedHashMap<>();
        hcTime.put("HC-empty", climb(w, new Dag(w.nodes()), lex, row, "HC-empty@shd-run", wTime, hc));
        hcTime.put("HC-maj", climb(w, OrientationChooser.majoritySkeletonOriented(w), lex, row, "HC-maj@shd-run", wTime, hc));
        emitBestBy(shdIn, row, "HC-best-free@shd", hc, hcTime, wTime, inTime);
        t = System.currentTimeMillis();
        Dag gp = unionOf(dags);
        double tGp = (System.currentTimeMillis() - t) / 1000.0;
        hcTime.put("HC-gplus", climb(w, new Dag(gp), lex, row, "HC-gplus@shd-run", wTime + tGp, hc));
        emitBestBy(shdIn, row, "HC-best@shd", hc, hcTime, wTime, inTime);

        // Greedy-Ea: treewidth sweep selected by SHD
        t = System.currentTimeMillis();
        InputUnion union = new InputUnion(dags);
        List<Edge> arcs = union.byFrequency();
        int twMax = Utils.getTreeWidth(union.union());
        Dag bestG = null; best = Double.POSITIVE_INFINITY; int bestB = -1;
        for (int b : budgetGrid(twMax)) {
            Dag g = union.greedyEa(arcs, b);
            double v = shdIn.applyAsDouble(g);
            if (v < best) { best = v; bestG = g; bestB = b; }
        }
        row.emit("Greedy-Ea@shd", "tw" + bestB + "/" + twMax, bestG, inTime + (System.currentTimeMillis() - t) / 1000.0);
    }

    /** PHC-G+ with the SHD-oriented objective: skeleton + immoralities, moral as tie-break. */
    static void runShdClass(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t = System.currentTimeMillis();
        Dag gp = unionOf(dags);
        ImmoralityWeights imm = new ImmoralityWeights(dags, w);
        StructuralHillClimb s = new StructuralHillClimb(w);
        s.moralWeight = 1e-3 / w.r();
        s.skelWeight = 1.0;
        s.imm = imm;
        s.immWeight = 1.0;
        Dag cls = s.search(gp, TreewidthBudget.unbounded());
        row.emit("HC-gplus@shd", "-", cls, wTime + (System.currentTimeMillis() - t) / 1000.0);
    }

    /**
     * PHC with a trajectory, like MCBNC: every point of the descent (and the
     * start) is scored by the mean CPDAG-SHD to the inputs and the best one is
     * returned. The objective still drives the search; only the returned point
     * changes, which is exactly what theta selection does for MCBNC.
     */
    static void runTrajectory(List<Dag> dags, PairWeights w, Row row, double wTime) {
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        java.util.function.ToDoubleFunction<Dag> shdIn = g -> counts.mean(cpdag(g));
        double lex = 1.0 / (2 * w.r());
        long t;

        Map<String, Dag> starts = new LinkedHashMap<>();
        // The descent from G+ is not scored: in the pilot its trajectory never beat
        // its endpoint under SHD, and scoring every step of it is the expensive part.
        starts.put("empty", new Dag(w.nodes()));
        starts.put("maj", OrientationChooser.majoritySkeletonOriented(w));
        Map<String, Dag> bestOf = new LinkedHashMap<>();
        Map<String, Double> bestVal = new LinkedHashMap<>();
        Map<String, Double> took = new LinkedHashMap<>();
        for (Map.Entry<String, Dag> e : starts.entrySet()) {
            final Dag[] best = {new Dag(e.getValue())};
            final double[] bv = {shdIn.applyAsDouble(e.getValue())};
            StructuralHillClimb s = new StructuralHillClimb(w);
            s.skelWeight = lex;
            s.onStep = g -> {
                double v = shdIn.applyAsDouble(g);
                if (v < bv[0]) { bv[0] = v; best[0] = new Dag(g); }
            };
            t = System.currentTimeMillis();
            s.search(new Dag(e.getValue()), TreewidthBudget.unbounded());
            double time = wTime + (System.currentTimeMillis() - t) / 1000.0;
            bestOf.put(e.getKey(), best[0]);
            bestVal.put(e.getKey(), bv[0]);
            took.put(e.getKey(), time);
        }
        String fk = bestVal.get("empty") <= bestVal.get("maj") ? "empty" : "maj";
        row.emit("HC-best-free@traj", fk, bestOf.get(fk), took.get("empty") + took.get("maj") - wTime);
    }

    /** Like emitBest, but the data-free criterion is a caller-supplied distance to the inputs. */
    static void emitBestBy(java.util.function.ToDoubleFunction<Dag> crit, Row row, String name,
                           Map<String, Dag> hc, Map<String, Double> times, double wTime, double extra) {
        String bestK = null; double bestV = Double.POSITIVE_INFINITY;
        for (Map.Entry<String, Dag> e : hc.entrySet()) {
            double v = crit.applyAsDouble(e.getValue());
            if (v < bestV) { bestV = v; bestK = e.getKey(); }
        }
        double total = extra - wTime * (times.size() - 1);
        for (double x : times.values()) total += x;
        row.emit(name, bestK, hc.get(bestK), total);
    }

    /**
     * One sweep of MCBNC from the union to the empty graph, as published: deletions of backward equivalence
     * search on the CPDAG, rebuilt after each one. MCBNC returns, for each threshold theta, the graph left when
     * the next deletion costs more than theta, so its candidates are the graphs before each new maximum of the
     * cost, and the empty one. The one closest to the inputs is returned under both protocols, by D_M (MCBNC)
     * and by the mean SHD (MCBNC@shd). The rows MCBNC-all take every graph of the sweep as a candidate.
     * Both distances are functions of the equivalence class, so they are computed on the CPDAG. Each row is
     * charged the sweep and the scoring of its own candidates, plus "before", the time of a union built elsewhere.
     */
    static void sweepMcbnc(Dag union, List<Dag> dags, PairWeights w, Row row, long start, double before) {
        long t0 = System.nanoTime();
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        double prepare = (System.nanoTime() - t0) / 1e9;
        Graph[][] best = new Graph[2][2];                    // [protocol][0: thresholds, 1: every graph]
        double[][] value = {{Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY}, {Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY}};
        int[][] at = new int[2][2];
        double[][] spent = new double[2][2];
        double scoring = 0;

        McbncSweep sweep = new McbncSweep(dags, union, 10);
        int step = 0, top = 0;
        boolean more = true;
        while (more) {
            Graph g = sweep.cpdag();
            more = sweep.step();
            boolean threshold = !more || sweep.lastCost > top;
            if (more) top = Math.max(top, sweep.lastCost);
            for (int p = 0; p < 2; p++) {
                long a = System.nanoTime();
                double v = p == 0 ? w.objectiveOfMoral(Utils.moralize(g)) : counts.total(g);
                double s = (System.nanoTime() - a) / 1e9;
                scoring += s;
                for (int all = threshold ? 0 : 1; all < 2; all++) {
                    spent[p][all] += s;
                    if (v < value[p][all]) { value[p][all] = v; best[p][all] = g; at[p][all] = step; }
                }
            }
            step++;
        }
        double search = before + (System.currentTimeMillis() - start) / 1000.0 - scoring - prepare;
        for (int all = 0; all < 2; all++) for (int p = 0; p < 2; p++)
            row.emit((all == 0 ? "MCBNC" : "MCBNC-all") + (p == 0 ? "" : "@shd"), "step" + at[p][all] + "/" + step,
                    extension(best[p][all]), search + spent[p][all] + (p == 0 ? 0 : prepare));
    }

    /** The union G+ that MCBNC prunes. */
    static Dag unionOf(List<Dag> dags) {
        return new InputUnion(dags).union();
    }

    static void runMcbnc(List<Dag> dags, PairWeights w, Row row) {
        long t = System.currentTimeMillis();
        sweepMcbnc(unionOf(dags), dags, w, row, t, 0);
    }

    /**
     * References without a search: the empty graph, and the aggregation of DAGBag with a reversed arc at
     * cost 1, as in our SHD (DAGBag), and at cost 2 (DAGBag2).
     */
    static void runReferences(PairWeights w, Row row, double wTime) {
        row.emit("empty", "-", new Dag(w.nodes()), 0);
        for (int alpha = 1; alpha <= 2; alpha++) {
            long t = System.currentTimeMillis();
            Dag g = DagBag.build(w, alpha);
            row.emit(alpha == 1 ? "DAGBag" : "DAGBag2", "-", g, wTime + (System.currentTimeMillis() - t) / 1000.0);
        }
    }

    // -----------------------------------------------------------------------
    // Shared union. On the large networks G+ dominates the cost of every method
    // that starts from it, so it is built once per replicate (group gplus), stored
    // as an arc list next to its build time, and read back by the groups that
    // start from it (phcg, mcg), the way the GES DAGs of the clients are cached.
    // Their rows are still charged the stored build time, so the time column
    // keeps its meaning and the search time is the difference with the G+ row.
    // -----------------------------------------------------------------------

    static File unionFile(String net, int r, int rep, String tag) {
        String dir = System.getProperty("gplusDir", "./results/greedy/gplus");
        return new File(dir, "gplus-n" + tag + "-" + net + "-r" + r + "-rep" + rep + ".txt");
    }

    /** Builds the union the way MCBNC does and stores it with its build time. */
    static void buildUnion(List<Dag> dags, PairWeights w, File f) throws Exception {
        long t = System.currentTimeMillis();
        Dag gp = unionOf(dags);
        double seconds = (System.currentTimeMillis() - t) / 1000.0;
        f.getParentFile().mkdirs();
        File tmp = new File(f.getPath() + ".tmp");
        try (PrintWriter pw = new PrintWriter(new FileWriter(tmp))) {
            pw.println(String.format(Locale.US, "%.4f", seconds));
            for (Edge e : gp.getEdges()) {
                Node x = e.getNode1(), y = e.getNode2();
                if (!gp.isParentOf(x, y)) { Node s = x; x = y; y = s; }
                pw.println(x.getName() + "\t" + y.getName());
            }
        }
        if (!tmp.renameTo(f)) throw new IllegalStateException("cannot write " + f);
    }

    /** Reads a stored union onto the nodes of the inputs; null when it has not been built. */
    static Object[] readUnion(PairWeights w, File f) throws Exception {
        if (!f.exists()) return null;
        Map<String, Node> byName = new HashMap<>();
        for (Node v : w.nodes()) byName.put(v.getName(), v);
        Dag gp = new Dag(w.nodes());
        double seconds;
        try (Scanner sc = new Scanner(f)) {
            seconds = Double.parseDouble(sc.nextLine().trim());
            while (sc.hasNextLine()) {
                String line = sc.nextLine();
                if (line.isEmpty()) continue;
                String[] p = line.split("\t");
                gp.addEdge(Edges.directedEdge(byName.get(p[0]), byName.get(p[1])));
            }
        }
        return new Object[]{gp, seconds};
    }

    static void runUnion(List<Dag> dags, PairWeights w, Row row, String net, int r, int rep, String tag) throws Exception {
        File f = unionFile(net, r, rep, tag);
        Object[] u = readUnion(w, f);
        if (u == null) {
            buildUnion(dags, w, f);
            u = readUnion(w, f);          // always on the nodes of the inputs, like the later groups
        }
        row.emit("G+", "-", (Dag) u[0], (Double) u[1]);
    }

    static Object[] storedUnion(PairWeights w, String net, int r, int rep, String tag) throws Exception {
        File f = unionFile(net, r, rep, tag);
        Object[] u = readUnion(w, f);
        if (u == null) throw new IllegalStateException("union not built yet: " + f);
        return u;
    }

    /** PHC-G+ from the stored union. */
    static void runPhcFromUnion(List<Dag> dags, PairWeights w, Row row, double wTime,
                                String net, int r, int rep, String tag) throws Exception {
        Object[] u = storedUnion(w, net, r, rep, tag);
        climb(w, new Dag((Dag) u[0]), 1.0 / (2 * w.r()), row, "HC-gplus", wTime + (Double) u[1], null);
    }

    /** MCBNC from the stored union, selected under both protocols. */
    static void runMcbncFromUnion(List<Dag> dags, PairWeights w, Row row,
                                  String net, int r, int rep, String tag) throws Exception {
        Object[] u = storedUnion(w, net, r, rep, tag);
        long t = System.currentTimeMillis();
        sweepMcbnc((Dag) u[0], dags, w, row, t, (Double) u[1]);
    }

    /**
     * Greedy-Ea run the way MCBNC is run: sweep its control parameter (the
     * treewidth budget) and keep the output closest to the inputs. With no budget
     * it adds every arc and returns G+, so a single unbudgeted run is not the
     * method; neither is one arbitrary budget.
     */
    static void runGreedyEa(List<Dag> dags, PairWeights w, Row row) {
        long t = System.currentTimeMillis();
        InputUnion union = new InputUnion(dags);
        List<Edge> arcs = union.byFrequency();
        int twMax = Utils.getTreeWidth(union.union());
        Dag best = null; double bestVal = Double.POSITIVE_INFINITY; int bestB = -1;
        for (int b : budgetGrid(twMax)) {
            Dag g = union.greedyEa(arcs, b);
            double v = w.smhdOf(w.objectiveOfMoral(Utils.moralize(g)));
            if (v < bestVal) { bestVal = v; best = g; bestB = b; }
        }
        double time = (System.currentTimeMillis() - t) / 1000.0;
        row.emit("Greedy-Ea", "tw" + bestB + "/" + twMax, best, time);
    }

    // -----------------------------------------------------------------------
    // Revision groups (2026-10-14): a third start for PHC-Sel (the medoid), the
    // wider candidate pool, the weight lambda of the skeleton term, the averaged
    // network of bnlearn, PHC-Sel under a treewidth bound, and GES on the pooled
    // data as a reference that a data-free method cannot use.
    // -----------------------------------------------------------------------

    /** The input closest to the others under D_M. */
    static Dag medoidMoral(PairWeights w, List<Dag> dags) {
        Dag best = null; double bv = Double.POSITIVE_INFINITY;
        for (Dag d : dags) {
            double v = w.smhdOf(w.objectiveOfMoral(Utils.moralize(d)));
            if (v < bv) { bv = v; best = d; }
        }
        return best;
    }

    /** A copy of g on the node objects of the weights, so the trackers can use it. */
    static Dag onNodes(PairWeights w, Graph g) {
        Map<String, Node> byName = new HashMap<>();
        for (Node v : w.nodes()) byName.put(v.getName(), v);
        Dag out = new Dag(w.nodes());
        for (Edge e : g.getEdges()) {
            Node a = Edges.getDirectedEdgeTail(e), b = Edges.getDirectedEdgeHead(e);
            out.addEdge(Edges.directedEdge(byName.get(a.getName()), byName.get(b.getName())));
        }
        return out;
    }

    static double climbCfg(PairWeights w, Dag start, double lambda, boolean pool, TreewidthBudget tb,
                           Row row, String name, String param, double overhead, Map<String, Dag> keep) {
        StructuralHillClimb s = new StructuralHillClimb(w);
        s.skelWeight = lambda;
        s.poolMoral = pool;
        long t = System.currentTimeMillis();
        Dag g = s.search(start, tb);
        double time = overhead + (System.currentTimeMillis() - t) / 1000.0;
        if (row != null) row.emit(name, param, g, time);
        if (keep != null) keep.put(name, g);
        return time;
    }

    /**
     * Moral protocol. HC-medoid starts from the medoid; HC-best-free3 selects by
     * D_M among the climbs from the empty graph, the majority skeleton and the
     * medoid. The same selection is repeated with the wider pool ("-pool", also
     * over the two original starts as HC-best-free-pool) and with the skeleton
     * weight lambda in {0, 1/2, 1} instead of 1/(2r) ("-l0", "-lhalf", "-l1").
     * The averaged network has no selection; its param is the threshold.
     */
    static void runRevision(List<Dag> dags, PairWeights w, Dag gold, Graph goldCpdag, Row row, double wTime) {
        long t = System.currentTimeMillis();
        AveragedNetwork an = new AveragedNetwork();
        Dag avg = an.build(w);
        row.emit("avgNet", String.format(Locale.US, "%.2f", an.threshold), avg, wTime + (System.currentTimeMillis() - t) / 1000.0);

        t = System.currentTimeMillis();
        Dag med = medoidMoral(w, dags);
        double tMed = (System.currentTimeMillis() - t) / 1000.0;
        double lex = 1.0 / (2 * w.r());
        Object[][] cfg = {{"", lex, false}, {"-pool", lex, true}, {"-l0", 0.0, false}, {"-lhalf", 0.5, false}, {"-l1", 1.0, false}};
        for (Object[] c : cfg) {
            String sfx = (String) c[0];
            double lambda = (Double) c[1];
            boolean pool = (Boolean) c[2];
            boolean emitStarts = sfx.isEmpty() || sfx.equals("-pool");
            Map<String, Dag> hc = new LinkedHashMap<>();
            Map<String, Double> times = new LinkedHashMap<>();
            Row r = emitStarts ? row : null;
            times.put("HC-empty" + sfx, climbCfg(w, new Dag(w.nodes()), lambda, pool, TreewidthBudget.unbounded(), r, "HC-empty" + sfx, "-", wTime, hc));
            times.put("HC-maj" + sfx, climbCfg(w, OrientationChooser.majoritySkeletonOriented(w), lambda, pool, TreewidthBudget.unbounded(), r, "HC-maj" + sfx, "-", wTime, hc));
            if (pool) emitBest(w, row, "HC-best-free-pool", hc, times, wTime);
            times.put("HC-medoid" + sfx, climbCfg(w, onNodes(w, med), lambda, pool, TreewidthBudget.unbounded(), r, "HC-medoid" + sfx, "-", wTime + tMed, hc));
            Object[] sel = emitBest(w, row, "HC-best-free3" + sfx, hc, times, wTime);
            if (sfx.equals("-pool"))
                emitWithCuts(w, row, "HC-best-free3-pool-avg", null, (String) sel[0], (Dag) sel[1], (Double) sel[2], 0, moralCriterion(w));
        }
    }

    /**
     * Structural protocol, as runTrajectory: each climb is scored at every step by
     * the mean CPDAG-SHD to the inputs and the best point is kept, now from three
     * starts (empty, majority skeleton, medoid by that distance), with the original
     * pool (HC-best-free3@traj) and the wider one (HC-best-free3-pool@traj).
     */
    static void runRevisionTrajectory(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t0 = System.currentTimeMillis();
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        java.util.function.ToDoubleFunction<Dag> shdIn = g -> counts.mean(cpdag(g));
        Dag med = null; double bm = Double.POSITIVE_INFINITY;
        for (Dag d : dags) { double v = shdIn.applyAsDouble(d); if (v < bm) { bm = v; med = d; } }
        double tPre = (System.currentTimeMillis() - t0) / 1000.0;
        double lex = 1.0 / (2 * w.r());

        for (boolean pool : new boolean[]{false, true}) {
            Map<String, Dag> starts = new LinkedHashMap<>();
            starts.put("empty", new Dag(w.nodes()));
            starts.put("maj", OrientationChooser.majoritySkeletonOriented(w));
            starts.put("medoid", onNodes(w, med));
            String bestK = null; Dag bestG = null; double bestV = Double.POSITIVE_INFINITY, total = wTime + tPre;
            for (Map.Entry<String, Dag> e : starts.entrySet()) {
                final Dag[] best = {new Dag(e.getValue())};
                final double[] bv = {shdIn.applyAsDouble(e.getValue())};
                StructuralHillClimb s = new StructuralHillClimb(w);
                s.skelWeight = lex;
                s.poolMoral = pool;
                s.onStep = g -> {
                    double v = shdIn.applyAsDouble(g);
                    if (v < bv[0]) { bv[0] = v; best[0] = new Dag(g); }
                };
                long t = System.currentTimeMillis();
                s.search(new Dag(e.getValue()), TreewidthBudget.unbounded());
                total += (System.currentTimeMillis() - t) / 1000.0;
                if (bv[0] < bestV) { bestV = bv[0]; bestK = e.getKey(); bestG = best[0]; }
            }
            row.emit(pool ? "HC-best-free3-pool@traj" : "HC-best-free3@traj", bestK, bestG, total);
            if (pool) emitWithCuts(w, row, "HC-best-free3-pool-avg@traj", null, bestK, bestG, total, 0, shdIn);
        }
    }

    /**
     * The averaged network as a fourth start. Moral protocol: HC-avg (climb from it) and
     * HC-best-free4 (selection by D_M among empty, majority, medoid and averaged starts).
     * Structural protocol: HC-avg@traj and HC-best-free4@traj, trajectory selection by the mean
     * CPDAG-SHD to the inputs, the start itself included as a candidate.
     */
    static void runAvgStart(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t0 = System.currentTimeMillis();
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        java.util.function.ToDoubleFunction<Dag> shdIn = g -> counts.mean(cpdag(g));
        Dag medS = medoidBy(dags, shdIn);
        double tPre = (System.currentTimeMillis() - t0) / 1000.0;
        double lex = 1.0 / (2 * w.r());
        Dag avg = new AveragedNetwork().build(w);

        Map<String, Dag> hc = new LinkedHashMap<>();
        Map<String, Double> times = new LinkedHashMap<>();
        times.put("HC-empty", climbCfg(w, new Dag(w.nodes()), lex, false, TreewidthBudget.unbounded(), null, "HC-empty", "-", wTime, hc));
        times.put("HC-maj", climbCfg(w, OrientationChooser.majoritySkeletonOriented(w), lex, false, TreewidthBudget.unbounded(), null, "HC-maj", "-", wTime, hc));
        times.put("HC-medoid", climbCfg(w, onNodes(w, medoidMoral(w, dags)), lex, false, TreewidthBudget.unbounded(), null, "HC-medoid", "-", wTime, hc));
        times.put("HC-avg", climbCfg(w, new Dag(avg), lex, false, TreewidthBudget.unbounded(), row, "HC-avg", "-", wTime, hc));
        emitBest(w, row, "HC-best-free4", hc, times, wTime);

        Map<String, Dag> starts = new LinkedHashMap<>();
        starts.put("empty", new Dag(w.nodes()));
        starts.put("maj", OrientationChooser.majoritySkeletonOriented(w));
        starts.put("medoid", onNodes(w, medS));
        starts.put("avg", new Dag(avg));
        String bestK = null; Dag bestG = null; double bestV = Double.POSITIVE_INFINITY, total = wTime + tPre;
        for (Map.Entry<String, Dag> e : starts.entrySet()) {
            final Dag[] best = {new Dag(e.getValue())};
            final double[] bv = {shdIn.applyAsDouble(e.getValue())};
            StructuralHillClimb s = new StructuralHillClimb(w);
            s.skelWeight = lex;
            s.onStep = g -> {
                double v = shdIn.applyAsDouble(g);
                if (v < bv[0]) { bv[0] = v; best[0] = new Dag(g); }
            };
            long t = System.currentTimeMillis();
            s.search(new Dag(e.getValue()), TreewidthBudget.unbounded());
            total += (System.currentTimeMillis() - t) / 1000.0;
            if (e.getKey().equals("avg")) row.emit("HC-avg@traj", "-", best[0], wTime + tPre);
            if (bv[0] < bestV) { bestV = bv[0]; bestK = e.getKey(); bestG = best[0]; }
        }
        row.emit("HC-best-free4@traj", bestK, bestG, total);
    }

    /**
     * Removes arcs, least harmful first under the objective of the climb (moral
     * plus lambda times skeleton), until the graph fits the budget. Gives the
     * majority and medoid starts a feasible point under any bound.
     */
    static Dag pruneToBudget(PairWeights w, Dag g, TreewidthBudget tb, double lambda) {
        MoralGraphTracker t = new MoralGraphTracker(w, g);
        while (!tb.fits(g)) {
            Node bx = null, by = null; double bestGain = Double.POSITIVE_INFINITY;
            for (Edge e : new ArrayList<>(g.getEdges())) {
                Node x = Edges.getDirectedEdgeTail(e), y = Edges.getDirectedEdgeHead(e);
                double gain = t.gainRemoveArc(x, y) - lambda * w.wSkel(w.idx(x), w.idx(y));
                if (gain < bestGain) { bestGain = gain; bx = x; by = y; }
            }
            if (bx == null) break;
            t.removeArc(bx, by);
        }
        return g;
    }

    /**
     * PHC-Sel under the treewidth budgets of runBudget: the majority and medoid
     * starts are first pruned to the budget, then every start is climbed under it
     * and the output closest to the inputs (D_M) is returned as HC-best-free3.
     * The pruned starts are also reported alone (HC-maj-pruned, HC-medoid-pruned). With pool the
     * insertions range over P^M and every name carries "-pool" (group budget2p).
     */
    static void runBudgetSel(List<Dag> dags, PairWeights w, Row row, double wTime, boolean pool) {
        String sfx = pool ? "-pool" : "";
        int twMax = Utils.getTreeWidth(unionOf(dags));
        double lex = 1.0 / (2 * w.r());
        List<Integer> grid = new ArrayList<>();
        for (int b : new int[]{2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20}) if (b < twMax) grid.add(b);
        grid.add(twMax);
        Dag med = onNodes(w, medoidMoral(w, dags));
        Dag maj = OrientationChooser.majoritySkeletonOriented(w);
        for (int b : grid) {
            TreewidthBudget tb = new TreewidthBudget(b);
            String param = "b" + b + "/" + twMax;
            Map<String, Dag> hc = new LinkedHashMap<>();
            Map<String, Double> times = new LinkedHashMap<>();
            times.put("HC-empty", climbCfg(w, new Dag(w.nodes()), lex, pool, tb, null, "HC-empty", param, wTime, hc));
            long t = System.currentTimeMillis();
            Dag pm = pruneToBudget(w, new Dag(maj), tb, lex);
            double tp = (System.currentTimeMillis() - t) / 1000.0;
            times.put("HC-maj-pruned", climbCfg(w, pm, lex, pool, tb, row, "HC-maj-pruned" + sfx, param, wTime + tp, hc));
            t = System.currentTimeMillis();
            Dag pd = pruneToBudget(w, new Dag(med), tb, lex);
            tp = (System.currentTimeMillis() - t) / 1000.0;
            times.put("HC-medoid-pruned", climbCfg(w, pd, lex, pool, tb, row, "HC-medoid-pruned" + sfx, param, wTime + tp, hc));
            String bestK = null; double bestV = Double.POSITIVE_INFINITY;
            for (Map.Entry<String, Dag> e : hc.entrySet()) {
                double v = w.smhdOf(w.objectiveOfMoral(Utils.moralize(e.getValue())))
                        + w.skelOf(w.objectiveOfSkeleton(e.getValue())) * 1e-6;
                if (v < bestV) { bestV = v; bestK = e.getKey(); }
            }
            double total = -wTime * (times.size() - 1);
            for (double x : times.values()) total += x;
            row.emit("HC-best-free3" + sfx, param, hc.get(bestK), total);
            if (pool) emitWithCuts(w, row, "HC-best-free3-pool-avg", param, null, hc.get(bestK), total, b, moralCriterion(w));
        }
    }

    /**
     * GES on the pooled data of the r clients of the replicate (the first
     * sampleSize rows of each), the reference a data-free method gives up.
     * Learned beforehand, as the clients are.
     */
    static void runCentral(PairWeights w, Row row, String net, int r, int rep, int sampleSize) throws Exception {
        String[] x = ArcsToCache.read(new File("./results/Arcs-central/" + net + "_n" + sampleSize + "_r" + r + ".txt")).get(rep);
        row.emit("GES-central", String.valueOf(r * sampleSize), ArcsToCache.dag(w.nodes(), x[4]), Double.parseDouble(x[1]));
    }

    // -----------------------------------------------------------------------
    // Second revision (2026-11-06): the averaged network under treewidth bounds
    // and along its threshold trajectory, direction counts from compelled arcs
    // only, corrupted clients, and the test log-likelihood (LikelihoodEval).
    // -----------------------------------------------------------------------

    /** Mean CPDAG-SHD to the inputs, through the per-pair state counts. */
    static java.util.function.ToDoubleFunction<Dag> shdToInputs(List<Dag> dags) {
        List<Graph> in = new ArrayList<>();
        for (Dag d : dags) in.add(cpdag(d));
        CpdagShdCounts counts = new CpdagShdCounts(in);
        return g -> counts.mean(cpdag(g));
    }

    /** The input with the lowest crit, the first one on ties. */
    static Dag medoidBy(List<Dag> dags, java.util.function.ToDoubleFunction<Dag> crit) {
        Dag best = null;
        double bv = Double.POSITIVE_INFINITY;
        for (Dag d : dags) { double v = crit.applyAsDouble(d); if (v < bv) { bv = v; best = d; } }
        return best;
    }

    /**
     * The structural protocol of PHC-Sel: climbs from the empty graph, the majority
     * skeleton and the given medoid, every point scored by crit, best point kept.
     * Returns {start, graph, search seconds}.
     */
    static Object[] traj3(PairWeights w, Dag medoid, boolean pool, java.util.function.ToDoubleFunction<Dag> crit) {
        Map<String, Dag> starts = new LinkedHashMap<>();
        starts.put("empty", new Dag(w.nodes()));
        starts.put("maj", OrientationChooser.majoritySkeletonOriented(w));
        starts.put("medoid", onNodes(w, medoid));
        String bestK = null; Dag bestG = null; double bestV = Double.POSITIVE_INFINITY, total = 0;
        for (Map.Entry<String, Dag> e : starts.entrySet()) {
            final Dag[] best = {new Dag(e.getValue())};
            final double[] bv = {crit.applyAsDouble(e.getValue())};
            StructuralHillClimb s = new StructuralHillClimb(w);
            s.skelWeight = 1.0 / (2 * w.r());
            s.poolMoral = pool;
            s.onStep = g -> {
                double v = crit.applyAsDouble(g);
                if (v < bv[0]) { bv[0] = v; best[0] = new Dag(g); }
            };
            long t = System.currentTimeMillis();
            s.search(new Dag(e.getValue()), TreewidthBudget.unbounded());
            total += (System.currentTimeMillis() - t) / 1000.0;
            if (bv[0] < bestV) { bestV = bv[0]; bestK = e.getKey(); bestG = best[0]; }
        }
        return new Object[]{bestK, bestG, total};
    }

    /** The moral protocol of PHC-Sel (pool P^M): three starts, the output with the lowest D_M. */
    static void phcSelMoral(PairWeights w, List<Dag> dags, Row row, String suffix, double wTime) {
        double lex = 1.0 / (2 * w.r());
        long t = System.currentTimeMillis();
        Dag med = medoidMoral(w, dags);
        double tMed = (System.currentTimeMillis() - t) / 1000.0;
        Map<String, Dag> hc = new LinkedHashMap<>();
        Map<String, Double> times = new LinkedHashMap<>();
        times.put("HC-empty", climbCfg(w, new Dag(w.nodes()), lex, true, TreewidthBudget.unbounded(), null, "HC-empty", "-", wTime, hc));
        times.put("HC-maj", climbCfg(w, OrientationChooser.majoritySkeletonOriented(w), lex, true, TreewidthBudget.unbounded(), null, "HC-maj", "-", wTime, hc));
        times.put("HC-medoid", climbCfg(w, onNodes(w, med), lex, true, TreewidthBudget.unbounded(), null, "HC-medoid", "-", wTime + tMed, hc));
        Object[] sel = emitBest(w, row, "HC-best-free3-pool" + suffix, hc, times, wTime);
        emitWithCuts(w, row, "HC-best-free3-pool-avg" + suffix, null, (String) sel[0], (Dag) sel[1], (Double) sel[2], 0, moralCriterion(w));
    }

    /** The averaged network on the budget grid of runBudget, as "avgNet" and, selecting its threshold, "avgNet-sel", with param b/tw(G+). */
    static void runBudgetAvg(List<Dag> dags, PairWeights w, Row row, double wTime) {
        int twMax = Utils.getTreeWidth(unionOf(dags));
        List<Integer> grid = new ArrayList<>();
        for (int b : new int[]{2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20}) if (b < twMax) grid.add(b);
        grid.add(twMax);
        for (int b : grid) {
            long t = System.currentTimeMillis();
            Dag g = new AveragedNetwork().buildBounded(w, new TreewidthBudget(b));
            row.emit("avgNet", "b" + b + "/" + twMax, g, wTime + (System.currentTimeMillis() - t) / 1000.0);
            // every threshold under the same bound, the graph closest to the inputs
            Object[] cut = bestCut(w, b, moralCriterion(w));
            row.emit("avgNet-sel", "b" + b + "/" + twMax, (Dag) cut[1], wTime + (Double) cut[3]);
        }
    }

    /**
     * The averaged network along its threshold trajectory: every cut k = 0..r-1
     * (pairs with more than k adjacent inputs), the graph closest to the inputs
     * returned, by D_M (avgNet-sel) and by the mean CPDAG-SHD (avgNet@traj). This
     * gives the averaged network the selection that PHC-Sel and MCBNC have.
     */
    static void runAvgTraj(List<Dag> dags, PairWeights w, Row row, double wTime) {
        runAvgTraj(dags, w, row, wTime, "");
    }

    static void runAvgTraj(List<Dag> dags, PairWeights w, Row row, double wTime, String suffix) {
        long t0 = System.currentTimeMillis();
        java.util.function.ToDoubleFunction<Dag> shdIn = shdToInputs(dags);
        double inTime = (System.currentTimeMillis() - t0) / 1000.0;
        Dag bestM = null, bestS = null;
        double vm = Double.POSITIVE_INFINITY, vs = Double.POSITIVE_INFINITY, tm = 0, ts = 0;
        int km = -1, ks = -1;
        AveragedNetwork an = new AveragedNetwork();
        for (int k = 0; k < w.r(); k++) {
            long t = System.currentTimeMillis();
            Dag g = an.build(w, k, TreewidthBudget.unbounded());
            double tb = (System.currentTimeMillis() - t) / 1000.0;
            t = System.currentTimeMillis();
            double m = w.smhdOf(w.objectiveOfMoral(Utils.moralize(g))) + w.skelOf(w.objectiveOfSkeleton(g)) * 1e-6;
            tm += tb + (System.currentTimeMillis() - t) / 1000.0;
            if (m < vm) { vm = m; bestM = g; km = k; }
            t = System.currentTimeMillis();
            double s = shdIn.applyAsDouble(g);
            ts += tb + (System.currentTimeMillis() - t) / 1000.0;
            if (s < vs) { vs = s; bestS = g; ks = k; }
        }
        row.emit("avgNet-sel" + suffix, km + "/" + w.r(), bestM, wTime + tm);
        row.emit("avgNet@traj" + suffix, ks + "/" + w.r(), bestS, wTime + inTime + ts);
    }

    /**
     * Ablation of the arc directions: the counts that order the equal-gain moves of
     * PHC and orient the averaged network are taken from the compelled arcs of the
     * inputs' CPDAGs only. Rows: avgNet-cmp, avgNet-sel-cmp, HC-best-free3-pool-cmp (moral
     * protocol), avgNet@traj-cmp and HC-best-free3-pool@traj-cmp (structural protocol).
     */
    static void runCompelled(List<Dag> dags, PairWeights w, Row row, double wTime) {
        long t = System.currentTimeMillis();
        w.useCompelledDirections(dags);
        double tc = (System.currentTimeMillis() - t) / 1000.0;
        t = System.currentTimeMillis();
        AveragedNetwork an = new AveragedNetwork();
        Dag avg = an.build(w);
        row.emit("avgNet-cmp", String.format(Locale.US, "%.2f", an.threshold), avg, wTime + tc + (System.currentTimeMillis() - t) / 1000.0);
        runAvgTraj(dags, w, row, wTime + tc, "-cmp");
        phcSelMoral(w, dags, row, "-cmp", wTime + tc);
        t = System.currentTimeMillis();
        java.util.function.ToDoubleFunction<Dag> shdIn = shdToInputs(dags);
        Dag medS = medoidBy(dags, shdIn);
        double tPre = (System.currentTimeMillis() - t) / 1000.0;
        Object[] res = traj3(w, medS, true, shdIn);
        row.emit("HC-best-free3-pool@traj-cmp", (String) res[0], (Dag) res[1], wTime + tc + tPre + (Double) res[2]);
        emitWithCuts(w, row, "HC-best-free3-pool-avg@traj-cmp", null, (String) res[0], (Dag) res[1],
                wTime + tc + tPre + (Double) res[2], 0, shdIn);
    }

    /**
     * Corrupted clients. The last m inputs of the federation are replaced by random
     * DAGs with the same number of arcs as the inputs they replace: independent
     * draws ("rand") or one draw shared by all m ("coll", colluding clients), for
     * m = 0 and m = 10, 20 and 30 percent of r. The methods see the corrupted set;
     * clientMean is the mean over the honest inputs only, the reference a consensus
     * should still beat. param = "<kind>:<m>". Group corruptmc runs MCBNC instead,
     * under both protocols, on the same sets.
     */
    static void runCorrupt(List<Dag> honest, Dag gold, Graph goldCpdag, PrintWriter out, PrintWriter arcs, String tag,
                           String net, int r, int rep, boolean mcbnc) {
        List<Node> nodes = honest.get(0).getNodes();
        List<String[]> cfg = new ArrayList<>();
        cfg.add(new String[]{"none", "0"});
        for (String kind : new String[]{"rand", "coll"})
            for (double f : new double[]{0.1, 0.2, 0.3})
                cfg.add(new String[]{kind, String.valueOf((int) Math.round(f * r))});
        for (String[] c : cfg) {
            String kind = c[0];
            int m = Integer.parseInt(c[1]);
            Random rnd = new Random(((long) net.hashCode() * 1_000_003L + r) * 1_000_003L + rep * 7919L + kind.hashCode());
            List<Dag> dags = new ArrayList<>(honest.subList(0, r - m));
            Dag shared = null;
            for (int i = r - m; i < r; i++) {
                int e = honest.get(i).getNumEdges();
                if (kind.equals("coll")) {
                    if (shared == null) shared = randomDag(nodes, e, rnd);
                    dags.add(shared);
                } else dags.add(randomDag(nodes, e, rnd));
            }
            long t0 = System.currentTimeMillis();
            PairWeights w = new PairWeights(dags);
            double wTime = (System.currentTimeMillis() - t0) / 1000.0;
            String pre = prefix(tag, net, w, r, rep);
            String param = kind + ":" + m;
            Row row = (method, p, g, time) -> {
                out.println(pre + "," + method + "," + param + "," + metrics(w, g, gold, goldCpdag, time));
                out.flush();
                store(arcs, r, rep, method, param, g);
            };
            if (mcbnc) {
                runMcbnc(dags, w, row);
                continue;
            }
            double[] acc = new double[8];
            for (Dag d : honest.subList(0, r - m)) {
                String[] x = metrics(w, d, gold, goldCpdag, 0).split(",");
                for (int k = 0; k < 8; k++) acc[k] += Double.parseDouble(x[k]);
            }
            StringBuilder sb = new StringBuilder();
            for (int k = 0; k < 8; k++) sb.append(k == 0 ? "" : ",").append(String.format(Locale.US, "%.4f", acc[k] / (r - m)));
            out.println(pre + ",clientMean," + param + "," + sb);
            long t = System.currentTimeMillis();
            row.emit("medoid", param, medoidMoral(w, dags), wTime + (System.currentTimeMillis() - t) / 1000.0);
            t = System.currentTimeMillis();
            row.emit("avgNet", param, new AveragedNetwork().build(w), wTime + (System.currentTimeMillis() - t) / 1000.0);
            runAvgTraj(dags, w, row, wTime);
            runReferences(w, row, wTime);
            phcSelMoral(w, dags, row, "", wTime);
            t = System.currentTimeMillis();
            java.util.function.ToDoubleFunction<Dag> shdIn = shdToInputs(dags);
            Dag medS = medoidBy(dags, shdIn);
            double tPre = (System.currentTimeMillis() - t) / 1000.0;
            row.emit("medoid@shd", param, medS, wTime + tPre);
            Object[] res = traj3(w, medS, true, shdIn);
            row.emit("HC-best-free3-pool@traj", param, (Dag) res[1], wTime + tPre + (Double) res[2]);
            emitWithCuts(w, row, "HC-best-free3-pool-avg@traj", param, null, (Dag) res[1], wTime + tPre + (Double) res[2], 0, shdIn);
        }
    }

    /** A DAG with e arcs drawn uniformly among the pairs, oriented along a random order. */
    static Dag randomDag(List<Node> nodes, int e, Random rnd) {
        int n = nodes.size();
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < n; i++) order.add(i);
        Collections.shuffle(order, rnd);
        int[] pos = new int[n];
        for (int i = 0; i < n; i++) pos[order.get(i)] = i;
        long max = (long) n * (n - 1) / 2;
        e = (int) Math.min(e, max);
        Set<Long> chosen = new HashSet<>();
        Dag g = new Dag(nodes);
        while (chosen.size() < e) {
            int a = rnd.nextInt(n), b = rnd.nextInt(n);
            if (a == b) continue;
            if (pos[a] > pos[b]) { int s = a; a = b; b = s; }
            if (!chosen.add((long) a * n + b)) continue;
            g.addEdge(Edges.directedEdge(nodes.get(a), nodes.get(b)));
        }
        return g;
    }

    /** Every budget up to 12, then a coarser grid up to tw(G+). */
    static List<Integer> budgetGrid(int twMax) {
        List<Integer> out = new ArrayList<>();
        for (int b = 2; b <= Math.min(12, twMax); b++) out.add(b);
        for (int b : new int[]{15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200})
            if (b < twMax) out.add(b);
        if (twMax > 12 && !out.contains(twMax)) out.add(twMax);
        return out;
    }
}
