package bayesfl.experiments.utils;

import weka.classifiers.trees.RandomForest;
import weka.core.Instances;

/**
 * WEKA's random forest with the number of candidate attributes per node set from the number d of
 * attributes of the training data: the integer part of sqrt(d), or a fraction of d.
 */
public class FractionForest extends RandomForest {

    private static final long serialVersionUID = 1L;

    /** Fraction of the attributes; 0 for sqrt(d). */
    private final double fraction;

    public FractionForest(double fraction) {
        this.fraction = fraction;
    }

    @Override
    public void buildClassifier(Instances data) throws Exception {
        int d = data.numAttributes() - 1;
        setNumFeatures(Math.max(1, (int) (fraction > 0 ? fraction * d : Math.sqrt(d))));
        super.buildClassifier(data);
    }
}
