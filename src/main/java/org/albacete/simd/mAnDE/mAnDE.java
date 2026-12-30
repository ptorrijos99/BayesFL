/*
 *  The MIT License (MIT)
 *  
 *  Copyright (c) 2026 Universidad de Castilla-La Mancha, España
 *  
 *  Permission is hereby granted, free of charge, to any person obtaining a copy
 *  of this software and associated documentation files (the "Software"), to deal
 *  in the Software without restriction, including without limitation the rights
 *  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *  copies of the Software, and to permit persons to whom the Software is
 *  furnished to do so, subject to the following conditions:
 *  
 *  The above copyright notice and this permission notice shall be included in all
 *  copies or substantial portions of the Software.
 *  
 *  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *  SOFTWARE.
 */
/**
 *    mAnDETree.java
 *    Copyright (C) 2026 Universidad de Castilla-La Mancha, España
 *
 * @author Pablo Torrijos Arenas
 *
 */
package org.albacete.simd.mAnDE;

import java.io.Serializable;
import java.util.HashMap;
import java.util.List;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Enumeration;
import java.util.Vector;
import java.util.concurrent.ConcurrentHashMap;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.REPTree;
import weka.classifiers.trees.LMT;
import weka.classifiers.trees.RandomTree2;

import weka.core.Capabilities;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.OptionHandler;
import weka.core.Utils;
import weka.core.Option;

public class mAnDE extends AbstractClassifier implements
        OptionHandler, Serializable {

    /**
     * For serialisation.
     */
    private static final long serialVersionUID = 3545430914549890589L;

    // Auxiliary variables //
    /**
     * Instances (discretized).
     */
    protected Instances data;

    /**
     * Original (non-discretized) instances. Only kept when {@link #continuous}
     * is enabled, so that the conditional-Gaussian SPnDEs can read the numeric
     * values of their children.
     */
    protected Instances dataOriginal;

    /**
     * The DISCRETIZED test instance currently being classified, exposed so that
     * conditional-Gaussian SPnDEs can read the original numeric values of their
     * children during {@link #distributionForInstance}. Transient: prediction is
     * single-threaded per classifier instance.
     */
    public transient Instance currentNumericInstance;

    /**
     * When {@code true}, children are modelled with conditional-Gaussian
     * densities (HAODE-style: the super-parent stays discretized). When
     * {@code false}, the classic fully-discrete model is used (default).
     */
    private boolean continuous = false;

    /**
     * Empirical-Bayes prior degrees of freedom for the conditional-Gaussian
     * variance shrinkage (limma/regularized-DDA style). Each per-cell variance
     * is shrunk toward the child's pooled within-cell variance with weight
     * {@code d0}. {@code d0 = 0} disables shrinkage (per-cell MLE variance);
     * larger values shrink more aggressively, which helps the small-N /
     * high-dimensional regime (microarray). Only used when {@link #continuous}.
     */
    private double cgPriorVarDof = 3.0;

    /**
     * When {@code true} (and {@link #continuous}), the blended Naive Bayes
     * ({@link #addNB}) is built on the DISCRETIZED data instead of the original
     * numeric data. Avoids the overconfidence of a full-dimensional Gaussian NB
     * in high-dimensional (microarray) settings, and makes the NB term identical
     * across discrete/CG modes so a CG-vs-discrete comparison isolates the SPnDE
     * parameterisation. Ignored when {@link #continuous} is {@code false}.
     */
    private boolean cgNBDiscretized = false;

    /**
     * When {@code true} (and {@link #continuous}), numeric children are modelled
     * with a Student-t conditional density (heavy tails) instead of a Gaussian.
     * Used to test empirically whether heavy tails help; the location/scale are
     * the same per-cell mean / shrunk variance as the Gaussian.
     */
    private boolean cgStudentT = false;

    /** Degrees of freedom of the Student-t child density (when {@link #cgStudentT}). */
    private double cgStudentDof = 3.0;

    /**
     * Exponent applied to the class prior P(y) in the CG SPnDEs. {@code 1.0}
     * keeps the empirical prior (default); {@code 0.0} yields a uniform class
     * prior, which mitigates the majority-class collapse on imbalanced data.
     * Only used when {@link #continuous}.
     */
    private double cgPriorWeight = 1.0;

    /**
     * Per-child parameterisation strategy for numeric children in the
     * conditional-Gaussian model ("hybrid"). Each numeric child is modelled
     * either with a Gaussian density or, like the discrete model, with a
     * supervised-discretized contingency table:
     * <ul>
     *   <li>{@code "none"}    – all numeric children Gaussian (default).</li>
     *   <li>{@code "alldisc"} – all numeric children discretized (≈ discrete model; sanity check).</li>
     *   <li>{@code "manybins"} – discretized iff the supervised discretizer produced ≥3 bins (multimodal), Gaussian if exactly 2 (single threshold). All tree-selected children already have ≥2 bins.</li>
     *   <li>{@code "ll"}      – per child, whichever gives lower single-child training class-posterior log-loss.</li>
     * </ul>
     * Only used when {@link #continuous}.
     */
    private String cgHybrid = "none";

    /**
     * Temperature applied to the summed child log-densities (likelihood) of each
     * CG SPnDE before the per-class softmax: {@code total = logP(y,Xi) +
     * (sum log density)/T}. {@code T=1} is the plain model; {@code T>1} flattens
     * the over-confident likelihood (the product over correlated genes
     * over-counts evidence and saturates the softmax). Only used when
     * {@link #continuous}.
     */
    private double cgTemperature = 1.0;

    /**
     * Discriminative combination of the components ("stacking"). {@code "none"}
     * averages the component posteriors (default). {@code "l1"} / {@code "l2"}
     * fit a regularised logistic regression on the log-posteriors that the
     * components and the Naive Bayes give to held-out training instances
     * (internal cross-validation over the tables; the structure is kept), and
     * use it to combine them at prediction time.
     */
    private String stack = "none";

    /** Regularisation constant of the stacking model. */
    private double stackC = 1.0;

    /** Folds of the internal cross-validation of the stacking. */
    private static final int STACK_FOLDS = 5;

    /** Floor of a component posterior before taking its logarithm. */
    private static final double STACK_FLOOR = 1e-4;

    private transient de.bwaldvogel.liblinear.Model stackModel;

    /** Components in the order of the stacking features. */
    private transient List<mSPnDE> stackOrder;

    /**
     * Where the components come from: "trees" (default, the super-parents and children found in the
     * trees), "full" (the complete AnDE), "fs&lt;k&gt;" (the complete AnDE over the k attributes with
     * the highest mutual information with the class), and "vote" or "tree" (the trees themselves,
     * with the class distributions of their bags or estimated on the training data as the tables
     * of the SPnDEs; see {@link mTree}). All but the first are control experiments.
     */
    private String structure = "trees";

    /**
     * How the stacked regression is checked against the average: "internal" (default) uses the
     * posteriors held out from the parameters only; "nested" repeats the whole learning
     * (discretisation, trees, parameters, regression) without each internal fold and compares the two
     * combinations on it; "refit" repeats discretisation, trees and parameters without each internal
     * fold and uses those posteriors for both the regression and the check. "clean" is "nested"
     * without the internal check and the diagnosis: the regression is only fitted when it is kept.
     */
    private String stackCheck = "internal";

    /** Keep the regression even if the check prefers the average, to evaluate both. */
    private boolean diagnose = false;

    /** Result of the check when {@link #diagnose} is set. */
    private transient boolean stackChosen;

    /** "average" or "stack" to force one combination when {@link #diagnose} is set. */
    private transient String forced;

    /**
     * Cases of the training data classified right by the average and by the regression in the
     * internal check and in the nested one (-1 when not computed).
     */
    public transient int[] checkHits = {-1, -1, -1, -1};

    /** Attributes with more than one value after the discretisation of the last training data. */
    public transient int nonConstant;

    /** Seed of the random children of {@link #ablateChildren}. */
    private int ablationSeed = 0;

    /** Original training data, kept while learning when {@link #stackCheck} needs them. */
    private transient Instances raw;

    public void setStructure(String structure) {
        this.structure = structure;
    }

    public void setStackCheck(String stackCheck) {
        this.stackCheck = stackCheck;
        this.diagnose = stackCheck.equals("nested") || stackCheck.equals("refit");
    }

    public void setForced(String forced) {
        this.forced = forced;
    }

    public void setAblationSeed(int ablationSeed) {
        this.ablationSeed = ablationSeed;
    }

    /** Whether the last model combines its components with the regression. */
    public boolean isStacked() {
        return stackModel != null && (!diagnose || stackChosen);
    }

    /**
     * The discretisation filter.
     */
    protected weka.filters.supervised.attribute.Discretize discretizer = null;

    /**
     * HashMap containing the mSPnDEs.
     */
    public ConcurrentHashMap<Object, mSPnDE> mSPnDEs;

    /**
     * Number of values per variable.
     */
    public int[] varNumValues;

    /**
     * Number of values of the class.
     */
    public int classNumValues;

    /**
     * Index of the class.
     */
    public int y;

    /**
     * Number of instances.
     */
    public int numInstances;

    /**
     * Naive Bayes for NB mode.
     */
    private NaiveBayes nb;

    /**
     * Indicates whether Naive Bayes mode is enabled.
     */
    private boolean modeNB = false;

    // mAnDETree parameters //
    /**
     * Configure the base classifier in ensembles
     */
    private String baseClass = "Base";

    /**
     * If desired, configure the ensemble classifier
     */
    private String ensemble = "Bagging";

    /**
     * Prune decision trees.
     */
    private boolean pruning = true;

    /**
     * Learn the bagged trees without the attributes that the discretisation leaves with a
     * single value. Their gain is zero, so they are never split on and the trees (and the
     * ensemble) are the same; only the cost of evaluating them at every node is saved.
     */
    private boolean dropConstantAttributes = true;

    /**
     * Build the bagged trees with {@link RandomTree2#baggedStructures} (when the discretised data
     * is all nominal) instead of WEKA's Bagging and RandomTree. The trees are the same; only
     * their structure is built, on the data stored once by columns.
     */
    private boolean fastTrees = true;

    /**
     * Percentage of instances to be used to make each tree in the assembly.
     */
    private double bagSize = 100;

    /**
     * Number of trees that the algorithm make in the structural learning.
     */
    private int nTrees = 100;

    /**
     * n of the mAnDETree.
     */
    private int n = 1;

    private double addNB = 0.4;

    /**
     * Minimum number of Instances to create a tree.
     */
    private final int minimumInstances = 3;

    /**
     * Create the structure of the classifier taking into account the
     * established parameters.
     *
     * @param instances Instances to classify.
     */
    @Override
    public void buildClassifier(Instances instances) throws Exception {
        modeNB = false;
        stackModel = null;
        stackChosen = false;
        forced = null;
        checkHits = new int[] {-1, -1, -1, -1};

        checkData(instances);
        raw = stackCheck.equals("internal") ? null : instances;
        nonConstant = splitCandidates(data, true).length;

        if (structure.startsWith("f")) {
            fixedStructure();
        } else {
            buildTrees();
        }

        ablateChildren();

        calculateTables_mSPnDEs();
        raw = null;
    }

    /** The complete AnDE over all the attributes ("full") or the k best ranked ("fs&lt;k&gt;"). */
    private void fixedStructure() {
        mSPnDEs = new ConcurrentHashMap<>();
        int[] atts = splitCandidates(data, false);
        if (structure.startsWith("fs")) {
            int k = Math.min(Integer.parseInt(structure.substring(2)), atts.length);
            Integer[] ranked = new Integer[atts.length];
            double[] mi = new double[data.numAttributes()];
            for (int i = 0; i < atts.length; i++) {
                ranked[i] = atts[i];
                mi[atts[i]] = data.attribute(atts[i]).numValues() > 1 ? classMutualInformation(atts[i]) : 0;
            }
            Arrays.sort(ranked, (a, b) -> Double.compare(mi[b], mi[a]));
            atts = new int[k];
            for (int i = 0; i < k; i++) {
                atts[i] = ranked[i];
            }
            Arrays.sort(atts);
        }
        List<Integer> all = new ArrayList<>();
        for (int a : atts) {
            all.add(a);
        }
        for (int i = 0; i < atts.length; i++) {
            if (n == 1) {
                mSP1DE h = new mSP1DE(atts[i]);
                h.moreChildren(all);
                mSPnDEs.put(atts[i], h);
            } else {
                for (int j = i + 1; j < atts.length; j++) {
                    mSP2DE h = new mSP2DE(atts[i], atts[j]);
                    for (int a : atts) {
                        if (a != atts[i] && a != atts[j]) {
                            h.moreChildren(a);
                        }
                    }
                    mSPnDEs.put((((long) atts[i]) << 32) | (atts[j] & 0xffffffffL), h);
                }
            }
        }
    }

    /**
     * Ablation of the child sets (n = 1 only): "none" keeps the variables adjacent in the trees,
     * "random" gives each component the same number of children drawn at random among the
     * non-constant attributes, and "mi" the same number of children taken from the top of the
     * ranking of the attributes by their mutual information with the class. "split" draws them at
     * random among the variables that split some node of the trees, and "cmi" takes those with the
     * highest mutual information with the class given the super-parent.
     */
    private String childAblation = "none";

    /** @param childAblation "none", "random" or "mi"; see {@link #childAblation}. */
    public void setChildAblation(String childAblation) {
        this.childAblation = childAblation;
    }

    private void ablateChildren() {
        if (childAblation.equals("none") || n != 1 || mSPnDEs.isEmpty()) {
            return;
        }
        int[] cand = splitCandidates(data, true);
        Integer[] ranked = new Integer[cand.length];
        for (int i = 0; i < cand.length; i++) ranked[i] = cand[i];
        if (childAblation.equals("mi")) {
            double[] mi = new double[data.numAttributes()];
            for (int j : cand) mi[j] = classMutualInformation(j);
            Arrays.sort(ranked, (a, b) -> Double.compare(mi[b], mi[a]));
        } else if (childAblation.equals("split")) {
            cand = mSPnDEs.keySet().stream().mapToInt(k -> (Integer) k).sorted().toArray();
        } else if (childAblation.equals("cmi")) {
            for (int j : cand) column(j);
            column(data.classIndex());
            final int[] candidates = cand;
            mSPnDEs.entrySet().parallelStream().forEach(e -> {
                int xi = (Integer) e.getKey();
                java.util.Set<Integer> children = e.getValue().getChildren();
                int k = Math.min(children.size(), candidates.length - 1);
                children.clear();
                double[] score = new double[data.numAttributes()];
                Integer[] order = new Integer[candidates.length];
                for (int i = 0; i < candidates.length; i++) {
                    order[i] = candidates[i];
                    score[candidates[i]] = candidates[i] == xi ? -1 : conditionalMutualInformation(candidates[i], xi);
                }
                Arrays.sort(order, (a, b) -> Double.compare(score[b], score[a]));
                for (int i = 0; i < k; i++) children.add(order[i]);
            });
            return;
        } else if (!childAblation.equals("random")) {
            throw new IllegalArgumentException("Unknown child ablation: " + childAblation);
        }
        for (java.util.Map.Entry<Object, mSPnDE> e : mSPnDEs.entrySet()) {
            int xi = (Integer) e.getKey();
            java.util.Set<Integer> children = e.getValue().getChildren();
            int k = Math.min(children.size(), cand.length - 1);
            children.clear();
            if (childAblation.equals("mi")) {
                for (int j = 0; j < ranked.length && children.size() < k; j++) {
                    if (ranked[j] != xi) children.add(ranked[j]);
                }
            } else {
                // Partial Fisher-Yates over the candidates, seeded by the super-parent
                int[] pool = cand.clone();
                java.util.Random rnd = new java.util.Random(1000003L * xi + numInstances + 7919L * 7919L * ablationSeed);
                int filled = 0;
                for (int j = 0; j < pool.length && filled < k; j++) {
                    int r = j + rnd.nextInt(pool.length - j);
                    int t = pool[j]; pool[j] = pool[r]; pool[r] = t;
                    if (pool[j] != xi) { children.add(pool[j]); filled++; }
                }
            }
        }
    }

    /** I(X_j; C | X_i) on the discretised training data. */
    private double conditionalMutualInformation(int j, int i) {
        int[] xj = column(j);
        int[] xi = column(i);
        int[] c = column(data.classIndex());
        int vj = Math.max(1, data.attribute(j).numValues());
        int vi = Math.max(1, data.attribute(i).numValues());
        int vc = data.classAttribute().numValues();
        double[] joint = new double[vi * vj * vc];
        double[] pj = new double[vi * vj];
        double[] pc = new double[vi * vc];
        double[] p = new double[vi];
        int m = c.length;
        for (int r = 0; r < m; r++) {
            joint[(xi[r] * vj + xj[r]) * vc + c[r]]++;
            pj[xi[r] * vj + xj[r]]++;
            pc[xi[r] * vc + c[r]]++;
            p[xi[r]]++;
        }
        double mi = 0;
        for (int s = 0; s < vi; s++) {
            for (int a = 0; a < vj; a++) {
                for (int b = 0; b < vc; b++) {
                    double q = joint[(s * vj + a) * vc + b];
                    if (q > 0) {
                        mi += q / m * Math.log(q * p[s] / (pj[s * vj + a] * pc[s * vc + b]));
                    }
                }
            }
        }
        return mi;
    }

    /** I(X_j; C) on the discretised training data. */
    private double classMutualInformation(int j) {
        int[] x = column(j);
        int[] c = column(data.classIndex());
        int vx = Math.max(1, data.attribute(j).numValues());
        int vc = data.classAttribute().numValues();
        double[][] joint = new double[vx][vc];
        double[] px = new double[vx];
        double[] pc = new double[vc];
        int m = x.length;
        for (int i = 0; i < m; i++) {
            joint[x[i]][c[i]]++;
            px[x[i]]++;
            pc[c[i]]++;
        }
        double mi = 0;
        for (int a = 0; a < vx; a++) {
            for (int b = 0; b < vc; b++) {
                if (joint[a][b] > 0) {
                    mi += joint[a][b] / m * Math.log(joint[a][b] * m / (px[a] * pc[b]));
                }
            }
        }
        return mi;
    }

    /**
     * Calculates the probabilities of class membership for the provided Test
     * Instance.
     *
     * @param instance Instance to classify.
     * @return Probability distribution of predicted class membership.
     * @throws java.lang.Exception
     */
    @Override
    public double[] distributionForInstance(Instance instance) throws Exception {
        double[] res = new double[classNumValues];

        final Instance instance_d;
        discretizer.input(instance);
        instance_d = discretizer.output();

        // In continuous mode the CG SPnDEs read the original numeric values from
        // this field. The blended NB is fed the raw numeric instance only when it
        // is a Gaussian NB (continuous and not built on discretized data).
        if (continuous) {
            currentNumericInstance = instance;
        }
        boolean gaussNB = continuous && !cgNBDiscretized;

        if (modeNB) {
            return nb.distributionForInstance(gaussNB ? instance : instance_d);
        }

        if (stackModel != null && (forced != null ? forced.equals("stack") : isStacked())) {
            double[] estimates = new double[stackModel.getNrClass()];
            de.bwaldvogel.liblinear.Linear.predictProbability(stackModel,
                    de.bwaldvogel.liblinear.DenseL2LR.toFeatures(stackFeatures(stackOrder, nb, instance_d, gaussNB ? instance : instance_d)),
                    estimates);
            int[] labels = stackModel.getLabels();
            for (int k = 0; k < labels.length; k++) {
                res[labels[k]] = estimates[k];
            }
            return res;
        }

        // Add up all the probabilities of the mSPnDEs
        mSPnDEs.values().forEach((spode) -> {
            double[] temp = spode.probsForInstance(instance_d, this);

            for (int i = 0; i < res.length; i++) {
                res[i] += temp[i];
            }
        });

        if (getAddNB() != 0) {
            double percentaje = getAddNB() * mSPnDEs.size();
            double[] temp = nb.distributionForInstance(gaussNB ? instance : instance_d);
            for (int i = 0; i < res.length; i++) {
                res[i] += percentaje * temp[i];
            }
        }

        /*
         * Normalize the result. If the sum is 0 (Utils.normalize will return
         * an IllegalArgumentException), we set the same value in each
         * possible value of the class.
         */
        try {
            Utils.normalize(res);
        } catch (IllegalArgumentException ex) {
            Arrays.fill(res, 1.0 / classNumValues);
        }

        return res;
    }

    /** Columns of {@link #data} read so far (see {@link #column}) and the data they belong to. */
    private transient int[][] dataColumns;
    private transient Instances dataColumnsOf;

    /**
     * Column {@code j} of the discretised training data, as the integers {@code (int) value}
     * (so a missing value reads 0, as {@code (int) inst.value(j)} does). Built on first use and
     * kept while {@link #data} is the same object, so the count tables of all the components read
     * contiguous arrays instead of every instance.
     */
    public synchronized int[] column(int j) {
        if (dataColumnsOf != data || dataColumns == null || dataColumns.length != data.numAttributes()) {
            dataColumns = new int[data.numAttributes()][];
            dataColumnsOf = data;
        }
        int[] c = dataColumns[j];
        if (c == null) {
            int m = data.numInstances();
            c = new int[m];
            for (int i = 0; i < m; i++) {
                c[i] = (int) data.get(i).value(j);
            }
            dataColumns[j] = c;
        }
        return c;
    }

    /** Numeric columns of {@link #dataOriginal} read so far and the data they belong to. */
    private transient double[][] originalColumns;
    private transient Instances originalColumnsOf;

    /**
     * Column {@code j} of the original (not discretised) training data, kept like
     * {@link #column} while {@link #dataOriginal} is the same object.
     */
    public synchronized double[] numericColumn(int j) {
        if (originalColumnsOf != dataOriginal || originalColumns == null
                || originalColumns.length != dataOriginal.numAttributes()) {
            originalColumns = new double[dataOriginal.numAttributes()][];
            originalColumnsOf = dataOriginal;
        }
        double[] c = originalColumns[j];
        if (c == null) {
            int m = dataOriginal.numInstances();
            c = new double[m];
            for (int i = 0; i < m; i++) {
                c[i] = dataOriginal.get(i).value(j);
            }
            originalColumns[j] = c;
        }
        return c;
    }

    public void initMetadata() {
        y = data.classIndex();
        classNumValues = data.classAttribute().numValues();
        varNumValues = new int[data.numAttributes()];
        for (int i = 0; i < varNumValues.length; i++) {
            varNumValues[i] = data.attribute(i).numValues();
        }
    }

    public void checkData(Instances instances) throws Exception {
        // Can the classifier work with this data?
        getCapabilities().testWithFail(instances);

        // Delete instances with no class
        instances.deleteWithMissingClass();

        // Keep a copy of the original (numeric) data for the conditional-Gaussian
        // path. Row order is preserved by the discretization filter, so dataOriginal
        // and data stay aligned instance-by-instance.
        if (continuous) {
            dataOriginal = new Instances(instances);
        }

        // Discretize instances
        // FastDiscretize: WEKA's MDL discretisation, same cut points, computed on arrays.
        discretizer = new FastDiscretize();
        discretizer.setInputFormat(instances);
        data = weka.filters.Filter.useFilter(instances, discretizer);
        numInstances = data.numInstances();
    }

    public void buildTrees() throws Exception {
        // We check that with this bagSize, we will have more than
        // minimumInstances instances (default 3)
        if (bagSize > 0) {
            while ((numInstances * (bagSize / 100)) < minimumInstances) {
                bagSize = 2 * bagSize;
            }
        }

        // Create the mSPnDE's
        build_mSPnDEs();
    }

    /**
     * Indices (in order, class included) of the attributes with more than one value, or null if
     * no attribute has a single value.
     */
    private static int[] nonConstantAttributes(Instances data) {
        int[] keep = new int[data.numAttributes()];
        int k = 0;
        for (int i = 0; i < data.numAttributes(); i++) {
            if (i == data.classIndex() || !data.attribute(i).isNominal() || data.attribute(i).numValues() > 1) {
                keep[k++] = i;
            }
        }
        return k == data.numAttributes() ? null : Arrays.copyOf(keep, k);
    }

    /** Whether every attribute, the class included, is nominal. */
    private static boolean allNominal(Instances data) {
        for (int i = 0; i < data.numAttributes(); i++) {
            if (!data.attribute(i).isNominal()) {
                return false;
            }
        }
        return true;
    }

    /** The attributes the trees may split on: all but the class, without the single-valued ones if asked. */
    private static int[] splitCandidates(Instances data, boolean dropConstant) {
        int[] atts = new int[data.numAttributes() - 1];
        int k = 0;
        for (int i = 0; i < data.numAttributes(); i++) {
            if (i != data.classIndex() && !(dropConstant && data.attribute(i).numValues() <= 1)) {
                atts[k++] = i;
            }
        }
        return Arrays.copyOf(atts, k);
    }

    /** The columns {@code keep} of {@code data}, in the same order, with the class set. */
    private static Instances selectAttributes(Instances data, int[] keep) throws Exception {
        weka.filters.unsupervised.attribute.Remove remove = new weka.filters.unsupervised.attribute.Remove();
        remove.setAttributeIndicesArray(keep);
        remove.setInvertSelection(true);
        remove.setInputFormat(data);
        Instances out = weka.filters.Filter.useFilter(data, remove);
        out.setClassIndex(Arrays.binarySearch(keep, data.classIndex()));
        return out;
    }

    /**
     * Create the necessary mSPnDE's, by running the trees set in the options...
     */
    private void build_mSPnDEs() throws Exception {
        mSPnDEs = new ConcurrentHashMap<>();

        List<Classifier> trees;
        Classifier base;

        switch (baseClass) {
            case "REPTree":
                base = new REPTree();
                if (!pruning) {
                    ((REPTree) base).setNoPruning(true);
                }
                break;
            case "LMT":
                base = new LMT();
                ((LMT) base).setNumBoostingIterations(nTrees);
                break;
            default:
                base = new J48();
                if (!pruning) {
                    ((J48) base).setUnpruned(true);
                }
                break;
        }

        if (!ensemble.equals("none")) {

            switch (getEnsemble()) {
                case "Bagging":
                    Bagging2 bagging = new Bagging2();
                    Classifier[] baggedTrees;
                    if (fastTrees && allNominal(data)) {
                        // Same trees as the Bagging2 + RandomTree2 branch below, built directly
                        // (see RandomTree2.baggedStructures).
                        int[] atts = splitCandidates(data, dropConstantAttributes);
                        baggedTrees = RandomTree2.baggedStructures(data, atts, nTrees, bagSize, bagging.getSeed());
                    } else {
                        bagging.setNumExecutionSlots(0);
                        RandomTree2 rtBase = new RandomTree2();
                        rtBase.setDoNotCheckCapabilities(true);
                        int[] keep = dropConstantAttributes ? nonConstantAttributes(data) : null;
                        Instances treeData = keep == null ? data : selectAttributes(data, keep);
                        rtBase.setKValue(treeData.numAttributes() - 1);  // all features, no random subsets
                        bagging.setClassifier(rtBase);
                        bagging.setNumIterations(nTrees);
                        bagging.setBagSizePercentDouble(bagSize);
                        bagging.buildClassifier(treeData);
                        if (keep != null) {
                            for (Classifier c : bagging.getClassifiers()) {
                                ((RandomTree2) c).remapAttributes(keep);
                            }
                        }
                        baggedTrees = bagging.getClassifiers();
                    }
                    if (structure.equals("vote") || structure.equals("tree")) {
                        for (int i = 0; i < baggedTrees.length; i++) {
                            mSPnDEs.put(i, ((RandomTree2) baggedTrees[i]).toComponent(data.numClasses(), structure.equals("tree")));
                        }
                        return;
                    }
                    if (n == 1) {
                        for (Classifier c : baggedTrees) {
                            ((RandomTree2) c).toSP1DE(mSPnDEs);
                        }
                        return;
                    } else {
                        for (Classifier c : baggedTrees) {
                            graphToSP2DE(((RandomTree2) c).toSP2DE());
                        }
                    }
                    break;
                case "AdaBoost":
                    AdaBoostM1_2 ab = new AdaBoostM1_2();
                    ab.setClassifier(base);
                    ab.setNumIterations(nTrees);
                    ab.buildClassifier(data);
                    trees = Arrays.asList(ab.getClassifiers());
                    break;
                case "RF":
                    RandomForest2 rf = new RandomForest2();
                    rf.setNumExecutionSlots(0);
                    rf.setNumIterations(nTrees);
                    rf.setBagSizePercentDouble(bagSize);
                    rf.buildClassifier(data);

                    if (n == 1) {
                        rf.toSP1DE(mSPnDEs);
                        return;
                    } else {
                        ArrayList<HashMap<Integer, NodeInt>> nodeTrees = rf.toSP2DEgraph();
                        for (HashMap<Integer, NodeInt> nodeTree : nodeTrees) {
                            graphToSP2DE(nodeTree);
                        }
                    }
                    break;
                case "LogitBoost":
                    LogitBoost2 lb = new LogitBoost2();
                    lb.setClassifier(base);
                    lb.setNumIterations(nTrees);
                    lb.buildClassifier(data);
                    trees = Arrays.asList(lb.getClassifiers());
                    break;
                default:
                    throw new Exception("Ensemble type not supported");
            }

            /*
             * trees.stream().forEach((tree) -> {
             * graphToSPnDE(treeParser(tree));
             * });
             */

        } else {
            base.buildClassifier(data);
            // graphToSPnDE(treeParser(base));
        }
    }

    /**
     * Prepares this mAnDE instance for prediction. Builds Naive Bayes when
     * {@code addNB != 0}, sets class/variable metadata, and builds each SPODE's
     * probability tables from local data — only if those tables are not already
     * populated. SPODEs whose tables come from a federated fusion (i.e. already
     * normalised) are left untouched so that local data does not overwrite the
     * federated parameters.
     */
    public void calculateTables_mSPnDEs() {
        boolean stacking = !stack.equals("none") && !mSPnDEs.isEmpty();
        if (getAddNB() != 0 || mSPnDEs.isEmpty() || stacking) {
            nb = new NaiveBayes();
            try {
                // Continuous mode: build a Gaussian NB on the original numeric data
                // (consistent with the CG SPnDEs) UNLESS cgNBDiscretized is set, in
                // which case use the discretized data (more robust in high-dim).
                boolean gaussNB = continuous && !cgNBDiscretized;
                nb.buildClassifier(gaussNB ? dataOriginal : data);
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }

        if (mSPnDEs.isEmpty()) {
            modeNB = true;
        }
        // If we have not run Naive Bayes, we calculate the mAnDETree tables.
        else {
            // Define global variables
            y = data.classIndex();
            classNumValues = data.classAttribute().numValues();
            varNumValues = new int[data.numAttributes()];
            for (int i = 0; i < varNumValues.length; i++) {
                varNumValues[i] = data.attribute(i).numValues();
            }

            // Conditional-Gaussian path: replace each (n=1) discrete mSP1DE by an
            // mSP1DE_CG that keeps the same structure (super-parent + children) but
            // models numeric children with Gaussian densities. The map key of an
            // SP1DE is its super-parent id, so no access to private state is needed.
            if (continuous && n == 1) {
                ConcurrentHashMap<Object, mSPnDE> converted = new ConcurrentHashMap<>();
                mSPnDEs.forEach((key, spode) -> {
                    mSP1DE_CG cg = new mSP1DE_CG((Integer) key);
                    cg.moreChildren(spode.getChildren());
                    converted.put(key, cg);
                });
                mSPnDEs = converted;
            }

            // Skip rebuild when every SPODE already carries probability tables —
            // i.e. when this mAnDE is wrapping a model produced by federated
            // parameter fusion (mAnDETree_Fusion_Params). Otherwise rebuild
            // from local data as before.
            boolean alreadyBuilt = mSPnDEs.values().stream().allMatch(mSPnDE::hasProbTables);
            if (stacking && !alreadyBuilt) {
                try {
                    if (stackCheck.equals("clean")) {
                        nestedCheck();
                        if (stackChosen) {
                            String rule = stack;
                            stack = stack.replace("auto", "");
                            try {
                                fitStack();
                            } finally {
                                stack = rule;
                            }
                        }
                    } else {
                        fitStack();
                        if (stackCheck.equals("nested")) {
                            nestedCheck();
                        }
                    }
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }
            if (!alreadyBuilt) {
                mSPnDEs.values().parallelStream().forEach(spode -> spode.buildTables(this));
            }
        }

        // We free up the discretized data space
        dataColumns = null;
        dataColumnsOf = null;
        originalColumns = null;
        originalColumnsOf = null;
        data.delete();
        if (dataOriginal != null) {
            dataOriginal.delete();
        }

        // Print data of mSPnDEs created
        /*
         * double var = 0;
         * double max = 0;
         * double min = Double.POSITIVE_INFINITY;
         * for (mSPnDE a : mSPnDEs.values()) {
         * if (a.getNChildren() > max)
         * max = a.getNChildren();
         * if (a.getNChildren() < min)
         * min = a.getNChildren();
         * var += a.getNChildren();
         * }
         * System.out.println("mSPnDEs," + mSPnDEs.size() + "," + (var/mSPnDEs.size()) +
         * "," + max + "," + min);
         */
    }

    /**
     * Learns the stacking model. The tables of every component and of the Naive
     * Bayes are estimated on STACK_FOLDS - 1 folds of the training data and
     * evaluated on the remaining one, so that the logistic regression is fitted
     * on posteriors of instances the tables have not seen.
     */
    private void fitStack() throws Exception {
        Instances full = data;
        Instances fullOriginal = dataOriginal;
        int m = full.numInstances();
        boolean gaussNB = continuous && !cgNBDiscretized;
        stackOrder = new ArrayList<>(mSPnDEs.values());

        int[] fold = stackFolds(full);

        boolean useFloat = STACK_FLOAT && !stack.startsWith("l1") && !diagnose;
        double[][] x = new double[m][];
        float[][] xf = useFloat ? new float[m][] : null;
        int floatAverageHits = 0;
        double[] labels = new double[m];
        try {
            for (int f = 0; f < STACK_FOLDS; f++) {
                if (stackCheck.equals("refit")) {
                    refitFeatures(f, fold, x, labels);
                    continue;
                }
                Instances train = new Instances(full, m);
                Instances trainOriginal = fullOriginal == null ? null : new Instances(fullOriginal, m);
                for (int i = 0; i < m; i++) {
                    if (fold[i] != f) {
                        train.add(full.get(i));
                        if (trainOriginal != null) trainOriginal.add(fullOriginal.get(i));
                    }
                }
                data = train;
                dataOriginal = trainOriginal;
                numInstances = train.numInstances();

                List<mSPnDE> experts = new ArrayList<>();
                for (mSPnDE spode : stackOrder) experts.add(spode.copyDeep());
                experts.parallelStream().forEach(spode -> spode.buildTables(this));
                NaiveBayes foldNB = new NaiveBayes();
                foldNB.buildClassifier(gaussNB ? trainOriginal : train);

                for (int i = 0; i < m; i++) {
                    if (fold[i] != f) continue;
                    if (continuous) currentNumericInstance = fullOriginal.get(i);
                    x[i] = stackFeatures(experts, foldNB, full.get(i), gaussNB ? fullOriginal.get(i) : full.get(i));
                    labels[i] = full.get(i).classValue();
                    if (useFloat) {
                        if (averageHit(x[i], (int) labels[i])) floatAverageHits++;
                        xf[i] = new float[x[i].length];
                        for (int j = 0; j < x[i].length; j++) xf[i][j] = (float) x[i][j];
                        x[i] = null;
                    }
                }
            }
        } finally {
            data = full;
            dataOriginal = fullOriginal;
            numInstances = m;
        }

        de.bwaldvogel.liblinear.Linear.disableDebugOutput();
        boolean l1 = stack.startsWith("l1");
        if (useFloat) {
            fitStackFloat(xf, labels, floatAverageHits);
            return;
        }
        de.bwaldvogel.liblinear.SolverType solver = l1
                ? de.bwaldvogel.liblinear.SolverType.L1R_LR : de.bwaldvogel.liblinear.SolverType.L2R_LR;
        de.bwaldvogel.liblinear.Parameter parameter = new de.bwaldvogel.liblinear.Parameter(solver, stackC, 0.01);
        // The L2 model is learnt on the dense rows (DenseL2LR: same solver and arithmetic as
        // liblinear, bitwise-identical weights, a fraction of the memory); L1 goes through liblinear.
        de.bwaldvogel.liblinear.Problem problem = null;
        if (l1) {
            problem = new de.bwaldvogel.liblinear.Problem();
            problem.l = m;
            problem.n = (stackOrder.size() + 1) * classNumValues + 1;
            problem.bias = 1;
            problem.x = new de.bwaldvogel.liblinear.Feature[m][];
            for (int i = 0; i < m; i++) problem.x[i] = de.bwaldvogel.liblinear.DenseL2LR.toFeatures(x[i]);
            problem.y = labels;
        }

        // "auto": keep the plain average unless the logistic regression, cross-validated on
        // the held-out posteriors, classifies more training instances than the average does.
        if (stack.endsWith("auto")) {
            int nExperts = stackOrder.size();
            int averageHits = 0;
            for (int i = 0; i < m; i++) {
                double[] average = new double[classNumValues];
                for (int e = 0; e <= nExperts; e++) {
                    double weight = e < nExperts ? 1.0 : getAddNB() * nExperts;
                    for (int c = 0; c < classNumValues; c++) {
                        average[c] += weight * Math.exp(x[i][e * classNumValues + c]);
                    }
                }
                if (Utils.maxIndex(average) == (int) labels[i]) averageHits++;
            }
            double[] predicted = new double[m];
            if (l1) {
                de.bwaldvogel.liblinear.Linear.crossValidation(problem, parameter, STACK_FOLDS, predicted);
            } else {
                de.bwaldvogel.liblinear.DenseL2LR.crossValidation(x, labels, 1, parameter, STACK_FOLDS, predicted);
            }
            int stackHits = 0;
            for (int i = 0; i < m; i++) {
                if (predicted[i] == labels[i]) stackHits++;
            }
            checkHits[0] = averageHits;
            checkHits[1] = stackHits;
            stackChosen = stackHits > averageHits;
            if (!stackChosen && !diagnose) {
                stackModel = null;
                return;
            }
        }
        stackModel = l1 ? de.bwaldvogel.liblinear.Linear.train(problem, parameter)
                : de.bwaldvogel.liblinear.DenseL2LR.train(x, labels, 1, parameter);
    }

    /** Stratified internal folds: instances of each class are dealt out in turn. */
    private int[] stackFolds(Instances full) {
        int m = full.numInstances();
        int[] fold = new int[m];
        int[] dealt = new int[full.numClasses()];
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < m; i++) order.add(i);
        java.util.Collections.shuffle(order, new java.util.Random(1));
        for (int i : order) {
            int c = (int) full.get(i).classValue();
            fold[i] = dealt[c]++ % STACK_FOLDS;
        }
        return fold;
    }

    /** A model with this configuration learnt from scratch on the original data without fold f. */
    private mAnDE learnWithout(int f, int[] fold, String stack) throws Exception {
        Instances train = new Instances(raw, raw.numInstances());
        for (int i = 0; i < fold.length; i++) {
            if (fold[i] != f) train.add(raw.get(i));
        }
        mAnDE sub = new mAnDE();
        sub.n = n;
        sub.nTrees = nTrees;
        sub.bagSize = bagSize;
        sub.ensemble = ensemble;
        sub.addNB = addNB;
        sub.continuous = continuous;
        sub.cgPriorVarDof = cgPriorVarDof;
        sub.cgNBDiscretized = cgNBDiscretized;
        sub.structure = structure;
        sub.stack = stack;
        sub.stackC = stackC;
        sub.buildClassifier(train);
        return sub;
    }

    /**
     * Decides between the average and the regression on internal folds left out of the whole
     * learning, supervised discretisation and trees included.
     */
    private void nestedCheck() throws Exception {
        int[] fold = stackFolds(raw);
        int averageHits = 0;
        int stackHits = 0;
        for (int f = 0; f < STACK_FOLDS; f++) {
            // diagnose is off in the copy, so its regression ("l2", no check) is always used
            // unless the average is forced
            mAnDE sub = learnWithout(f, fold, stack.replace("auto", ""));
            for (int i = 0; i < fold.length; i++) {
                if (fold[i] != f) continue;
                Instance inst = raw.get(i);
                int label = (int) inst.classValue();
                sub.setForced("average");
                if (Utils.maxIndex(sub.distributionForInstance(inst)) == label) averageHits++;
                sub.setForced("stack");
                if (Utils.maxIndex(sub.distributionForInstance(inst)) == label) stackHits++;
            }
        }
        checkHits[2] = averageHits;
        checkHits[3] = stackHits;
        stackChosen = stackHits > averageHits;
    }

    /**
     * Regression inputs of the cases of fold f from a model learnt from scratch without them. A
     * component of this model that the trees of that one do not have gives the class prior.
     */
    private void refitFeatures(int f, int[] fold, double[][] x, double[] labels) throws Exception {
        mAnDE sub = learnWithout(f, fold, "none");
        List<Object> keys = new ArrayList<>(mSPnDEs.keySet());
        double[] prior = new double[classNumValues];
        Arrays.fill(prior, 1);
        for (int i = 0; i < fold.length; i++) {
            if (fold[i] != f) prior[(int) raw.get(i).classValue()]++;
        }
        Utils.normalize(prior);
        boolean gaussNB = continuous && !cgNBDiscretized;
        for (int i = 0; i < fold.length; i++) {
            if (fold[i] != f) continue;
            Instance inst = raw.get(i);
            sub.discretizer.input(inst);
            Instance discretized = sub.discretizer.output();
            if (continuous) sub.currentNumericInstance = inst;
            double[] row = new double[(keys.size() + 1) * classNumValues + 1];
            int index = 0;
            for (int e = 0; e <= keys.size(); e++) {
                double[] p;
                if (e == keys.size()) {
                    p = sub.nb.distributionForInstance(gaussNB ? inst : discretized);
                } else {
                    mSPnDE h = sub.mSPnDEs.get(keys.get(e));
                    p = h == null ? prior : h.probsForInstance(discretized, sub);
                }
                for (int c = 0; c < classNumValues; c++) {
                    row[index++] = Math.log(Double.isNaN(p[c]) ? STACK_FLOOR : Math.max(p[c], STACK_FLOOR));
                }
            }
            row[index] = 1;
            x[i] = row;
            labels[i] = inst.classValue();
        }
    }

    /**
     * With -Dmande.stackFloat=true the L2 stacking problem is stored in float
     * (DenseL2LRFloat), which halves its memory. Off by default: the double path is
     * the one that reproduces liblinear bitwise.
     */
    private static final boolean STACK_FLOAT = Boolean.getBoolean("mande.stackFloat");

    /** Whether the average of the components (as in the "auto" rule of fitStack) classifies a row right. */
    private boolean averageHit(double[] row, int label) {
        int nExperts = stackOrder.size();
        double[] average = new double[classNumValues];
        for (int e = 0; e <= nExperts; e++) {
            double weight = e < nExperts ? 1.0 : getAddNB() * nExperts;
            for (int c = 0; c < classNumValues; c++) {
                average[c] += weight * Math.exp(row[e * classNumValues + c]);
            }
        }
        return Utils.maxIndex(average) == label;
    }

    /** fitStack for the L2 regression with the rows stored in float (already converted, row by row). */
    private void fitStackFloat(float[][] xf, double[] labels, int averageHits) {
        int m = xf.length;
        de.bwaldvogel.liblinear.Parameter parameter = new de.bwaldvogel.liblinear.Parameter(
                de.bwaldvogel.liblinear.SolverType.L2R_LR, stackC, 0.01);
        if (stack.endsWith("auto")) {
            double[] predicted = new double[m];
            de.bwaldvogel.liblinear.DenseL2LRFloat.crossValidation(xf, labels, 1, parameter, STACK_FOLDS, predicted);
            int stackHits = 0;
            for (int i = 0; i < m; i++) {
                if (predicted[i] == labels[i]) stackHits++;
            }
            if (stackHits <= averageHits) {
                stackModel = null;
                return;
            }
        }
        stackModel = de.bwaldvogel.liblinear.DenseL2LRFloat.train(xf, labels, 1, parameter);
    }

    /**
     * Log-posteriors of every component and of the Naive Bayes for an instance,
     * followed by the bias feature.
     */
    private double[] stackFeatures(List<mSPnDE> experts, NaiveBayes naive,
            Instance discretized, Instance forNB) throws Exception {
        int nFeatures = (experts.size() + 1) * classNumValues;
        double[] features = new double[nFeatures + 1];
        int index = 0;
        for (int e = 0; e <= experts.size(); e++) {
            double[] p = e < experts.size() ? experts.get(e).probsForInstance(discretized, this)
                    : naive.distributionForInstance(forNB);
            for (int c = 0; c < classNumValues; c++) {
                double v = Double.isNaN(p[c]) ? STACK_FLOOR : Math.max(p[c], STACK_FLOOR);
                features[index] = Math.log(v);
                index++;
            }
        }
        features[nFeatures] = 1;
        return features;
    }

    /** @param stack "none", "l1" or "l2"; see {@link #stack}. */
    public void setStack(String stack) {
        this.stack = stack;
    }

    /** @param c regularisation constant of the stacking model. */
    public void setStackC(double c) {
        this.stackC = c;
    }

    /**
     * Converts a HashMap<String,Node> to a representation of mA2DE.
     */
    private void graphToSP2DE(HashMap<Integer, NodeInt> nodes) {
        nodes.values().forEach((node) -> {
            node.getChildren().values().forEach((child) -> {
                toSP2DE(node.getId(), child.getId(), node.getParent().getId(),
                        node.getChildrenArray(child.getId()), child.getChildrenArray());
            });
        });
    }

    /**
     * Create an mSP2DE with the variables 'parent' and 'child' (linked in the
     * tree parser) if it doesn't already exist, and add the variables
     * 'grandparent', 'brothers' and 'grandchildren' as a dependency.
     *
     * @param parent        Name of the parent in the mSP2DE.
     * @param child         Name of the child in the mSP2DE.
     * @param grandparent   Name of the parent of the parent in the mSP2DE.
     * @param brothers      Name of the other children of the father in the mSP2DE.
     * @param grandchildren Name of the children of the child in the mSP2DE.
     */
    private void toSP2DE(Integer parent, Integer child, Integer grandparent,
            ArrayList<Integer> brothers, ArrayList<Integer> grandchildren) {
        long key;
        if (parent < child)
            key = (((long) parent) << 32) | (child & 0xffffffffL);
        else
            key = (((long) child) << 32) | (parent & 0xffffffffL);

        if (!mSPnDEs.containsKey(key)) {
            mSPnDEs.put(key, new mSP2DE(parent, child));
        }
        try {
            mSP2DE elem = ((mSP2DE) mSPnDEs.get(key));
            if (!grandparent.equals(parent)) {
                elem.moreChildren(grandparent);
            }
            elem.moreChildren(brothers);
            elem.moreChildren(grandchildren);
        } catch (NullPointerException ex) {
        }
    }

    /**
     * @param pruning The pruning hyperparameter to set.
     */
    public void setPruning(boolean pruning) {
        this.pruning = pruning;
    }

    /**
     * @param bagSize The bagSize hyperparameter to be set
     */
    public void setBagSize(double bagSize) {
        this.bagSize = bagSize;
    }

    public void setFastTrees(boolean fastTrees) {
        this.fastTrees = fastTrees;
    }

    public void setDropConstantAttributes(boolean dropConstantAttributes) {
        this.dropConstantAttributes = dropConstantAttributes;
    }

    /**
     * @param n The n hyperparameter to be set
     */
    public void setN(int n) {
        if (n > 0 && n <= 3) {
            this.n = n;
        }
    }

    /**
     * @param baseClass The baseClass hyperparameter to set
     */
    public void setBaseClass(String baseClass) {
        this.baseClass = baseClass;
    }

    /**
     * @param nTrees The nTrees to be set
     */
    public void setnTrees(int nTrees) {
        this.nTrees = nTrees;
    }

    /**
     * @param ensemble The ensemble to set
     */
    public void setEnsemble(String ensemble) {
        this.ensemble = ensemble;
    }

    /**
     * @param addNB The addNB to set
     */
    public void setAddNB(double addNB) {
        this.addNB = addNB;
    }

    /**
     * Enables/disables the conditional-Gaussian (HAODE-style) parameterisation.
     *
     * @param continuous {@code true} for conditional-Gaussian children,
     *                   {@code false} for the classic fully-discrete model.
     */
    public void setContinuous(boolean continuous) {
        this.continuous = continuous;
    }

    /**
     * @return whether the conditional-Gaussian parameterisation is enabled.
     */
    public boolean isContinuous() {
        return continuous;
    }

    /**
     * Sets the empirical-Bayes prior degrees of freedom for the
     * conditional-Gaussian variance shrinkage.
     *
     * @param d0 prior weight ({@code 0} = no shrinkage / per-cell MLE).
     */
    public void setCgPriorVarDof(double d0) {
        this.cgPriorVarDof = d0;
    }

    /**
     * @return the empirical-Bayes prior degrees of freedom used by the
     *         conditional-Gaussian variance shrinkage.
     */
    public double getCgPriorVarDof() {
        return cgPriorVarDof;
    }

    /** @param v build the blended NB on discretized data in continuous mode. */
    public void setCgNBDiscretized(boolean v) {
        this.cgNBDiscretized = v;
    }

    /** @param v use a Student-t conditional density for numeric children. */
    public void setCgStudentT(boolean v) {
        this.cgStudentT = v;
    }

    /** @return whether numeric children use a Student-t density. */
    public boolean isCgStudentT() {
        return cgStudentT;
    }

    /** @param dof degrees of freedom of the Student-t child density. */
    public void setCgStudentDof(double dof) {
        this.cgStudentDof = dof;
    }

    /** @return degrees of freedom of the Student-t child density. */
    public double getCgStudentDof() {
        return cgStudentDof;
    }

    /** @param w exponent on the class prior (1=empirical, 0=uniform/balanced). */
    public void setCgPriorWeight(double w) {
        this.cgPriorWeight = w;
    }

    /** @return the exponent applied to the class prior in CG SPnDEs. */
    public double getCgPriorWeight() {
        return cgPriorWeight;
    }

    /** @param s hybrid per-child strategy: none|alldisc|nbins|ll. */
    public void setCgHybrid(String s) {
        this.cgHybrid = s;
    }

    /** @return the hybrid per-child parameterisation strategy. */
    public String getCgHybrid() {
        return cgHybrid;
    }

    /** @param t temperature on the CG likelihood (1=plain, >1 flattens overconfidence). */
    public void setCgTemperature(double t) {
        this.cgTemperature = t;
    }

    /** @return the CG likelihood temperature. */
    public double getCgTemperature() {
        return cgTemperature;
    }

    /**
     * @return The pruning
     */
    public boolean isPruning() {
        return pruning;
    }

    /**
     * @return The bagSize
     */
    public double getBagSize() {
        return bagSize;
    }

    /**
     * @return The n
     */
    public int getN() {
        return n;
    }

    /**
     * @return The baseClass
     */
    public String getBaseClass() {
        return baseClass;
    }

    /**
     * @return The nTrees
     */
    public int getnTrees() {
        return nTrees;
    }

    /**
     * @return The ensemble
     */
    public String getEnsemble() {
        return ensemble;
    }

    /**
     * @return The addNB
     */
    public double getAddNB() {
        return addNB;
    }

    /**
     * Returns default capabilities of the classifier.
     *
     * @return The capabilities of this classifier.
     */
    @Override
    public Capabilities getCapabilities() {
        Capabilities result = super.getCapabilities();
        result.disableAll();

        // attributes
        result.enable(Capabilities.Capability.NOMINAL_ATTRIBUTES);
        result.enable(Capabilities.Capability.NUMERIC_ATTRIBUTES);
        result.enable(Capabilities.Capability.MISSING_VALUES);

        // class
        result.enable(Capabilities.Capability.NOMINAL_CLASS);
        result.enable(Capabilities.Capability.MISSING_CLASS_VALUES);

        return result;
    }

    /**
     * Returns an enumeration describing the available options
     *
     * @return an enumeration of all the available options
     */
    @Override
    public Enumeration listOptions() {
        Vector newVector = new Vector(6);

        newVector.addElement(new Option("\tn of the mAnDETree (1 or 2, default 1)\n", "N", 1, "-N <int>"));
        newVector.addElement(new Option("\tUse REPTree trees instead of J48 trees", "REP", 0, "-REP"));
        newVector.addElement(new Option("\tNOT performs pruning of decision trees", "P", 0, "-P"));
        newVector.addElement(new Option("\tRealise an ensemble of decision trees", "E", 0, "-E"));
        newVector
                .addElement(new Option("\tRealise the ensemble of decision trees using Random Forest", "RF", 0, "-RF"));
        newVector.addElement(
                new Option("\tSet the number of instances used to create each tree when using ensembles (0, 100]\n",
                        "B", 100, "-B <double>"));

        return newVector.elements();
    }

    /**
     * Convert a list of options to the hyperparameters of the algorithm.
     *
     * @param options Options to convert
     * @throws java.lang.Exception
     */
    @Override
    public void setOptions(String[] options) throws Exception {
        String N = Utils.getOption('N', options);
        if (N.length() != 0) {
            n = Integer.parseInt(N);
            if (n < 1 || n > 2) {
                n = 1;
            }
        } else {
            n = 1;
        }

        pruning = !Utils.getFlag("P", options);

        String Bag = Utils.getOption('B', options);
        if (Bag.length() != 0) {
            bagSize = Integer.parseInt(Bag);
        } else {
            bagSize = 100;
        }

        Utils.checkForRemainingOptions(options);
    }

    /**
     * Devuelve las opciones actuales del clasificador.
     *
     * @return Un array de strings que se pueda añadir a setOptions
     */
    @Override
    public String[] getOptions() {
        Vector result = new Vector();

        result.add("-N");
        result.add("" + n);

        if (!pruning) {
            result.add("-P");
        }

        result.add("-B");
        result.add("" + bagSize);

        return (String[]) result.toArray(new String[result.size()]);
    }

    /**
     * Main method to test this class.
     *
     * @param args options
     */
    public static void main(String[] args) {
        runClassifier(new mAnDE(), args);
    }

}
