package org.albacete.simd.mAnDE;

import java.io.Serializable;
import java.util.Collection;
import java.util.Collections;
import java.util.Set;

import bayesfl.privacy.NumericNoiseGenerator;
import weka.core.Instance;

/**
 * One of the trees of the ensemble used as a component by itself, in the place of the SPnDEs
 * extracted from it (control experiment: the vote of the trees that give MiniAnDE its structure).
 *
 * <p>The structure is fixed. With {@code refit = false} the leaves keep the class distribution of
 * the bag the tree was grown on, as in WEKA's Bagging. With {@code refit = true} they are estimated
 * by {@link #buildTables} on the data of the model, with Laplace smoothing, as the tables of the
 * SPnDEs are, so that the tree can be cross-fitted by the stacking. A node without instances takes
 * the distribution of its parent. Missing values go down every branch, weighted by its proportion.
 */
public class mTree implements mSPnDE, Serializable {

    private static final long serialVersionUID = 1L;

    /** Split attribute of every node (-1 in a leaf); node 0 is the root. */
    private final int[] att;
    /** Successors of every node, one per value of its split attribute. */
    private final int[][] next;
    /** Proportion of the bag in every successor. */
    private final double[][] prop;
    /** Class distribution of every node in the bag (normalised, inherited when empty). */
    private final double[][] bag;
    private final boolean refit;

    private double[][] probs;

    public mTree(int[] att, int[][] next, double[][] prop, double[][] bag, boolean refit) {
        this.att = att;
        this.next = next;
        this.prop = prop;
        this.bag = bag;
        this.refit = refit;
    }

    @Override
    public void buildTables(mAnDE model) {
        if (!refit) {
            probs = bag;
            return;
        }
        int o = model.classNumValues;
        double[][] counts = new double[att.length][o];
        for (int i = 0; i < model.numInstances; i++) {
            Instance inst = model.data.get(i);
            count(0, inst, (int) inst.classValue(), 1, counts);
        }
        double[] uniform = new double[o];
        java.util.Arrays.fill(uniform, 1.0 / o);
        double[][] p = new double[att.length][];
        smooth(0, uniform, counts, p);
        probs = p;
    }

    private void count(int node, Instance inst, int y, double w, double[][] counts) {
        while (true) {
            counts[node][y] += w;
            if (att[node] < 0) {
                return;
            }
            if (inst.isMissing(att[node])) {
                for (int k = 0; k < next[node].length; k++) {
                    if (prop[node][k] > 0) {
                        count(next[node][k], inst, y, w * prop[node][k], counts);
                    }
                }
                return;
            }
            node = next[node][(int) inst.value(att[node])];
        }
    }

    private void smooth(int node, double[] parent, double[][] counts, double[][] p) {
        double n = 0;
        for (double c : counts[node]) {
            n += c;
        }
        if (n > 0) {
            p[node] = new double[parent.length];
            for (int y = 0; y < parent.length; y++) {
                p[node][y] = (counts[node][y] + 1.0) / (n + parent.length);
            }
        } else {
            p[node] = parent;
        }
        if (att[node] >= 0) {
            for (int child : next[node]) {
                smooth(child, p[node], counts, p);
            }
        }
    }

    @Override
    public double[] probsForInstance(Instance inst, mAnDE model) {
        double[] res = new double[model.classNumValues];
        add(0, inst, 1, res);
        return res;
    }

    private void add(int node, Instance inst, double w, double[] res) {
        while (att[node] >= 0) {
            if (inst.isMissing(att[node])) {
                for (int k = 0; k < next[node].length; k++) {
                    if (prop[node][k] > 0) {
                        add(next[node][k], inst, w * prop[node][k], res);
                    }
                }
                return;
            }
            node = next[node][(int) inst.value(att[node])];
        }
        for (int y = 0; y < res.length; y++) {
            res[y] += w * probs[node][y];
        }
    }

    @Override
    public mSPnDE copyDeep() {
        return new mTree(att, next, prop, bag, refit);
    }

    @Override
    public boolean hasProbTables() {
        return probs != null;
    }

    @Override
    public void moreChildren(int child) {
        throw new UnsupportedOperationException();
    }

    @Override
    public void moreChildren(Collection<Integer> children) {
        throw new UnsupportedOperationException();
    }

    @Override
    public Set<Integer> getChildren() {
        return Collections.emptySet();
    }

    @Override
    public int getNChildren() {
        return 0;
    }

    @Override
    public void applyNoise(NumericNoiseGenerator noise) {
        throw new UnsupportedOperationException();
    }

    @Override
    public void buildCountTables(mAnDE model) {
        throw new UnsupportedOperationException();
    }

    @Override
    public void addCounts(mSPnDE other) {
        throw new UnsupportedOperationException();
    }

    @Override
    public void normalizeCounts() {
        throw new UnsupportedOperationException();
    }
}
