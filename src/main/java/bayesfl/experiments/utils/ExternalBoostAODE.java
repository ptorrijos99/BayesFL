package bayesfl.experiments.utils;

import weka.classifiers.AbstractClassifier;
import weka.core.Instance;
import weka.core.Instances;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * BoostAODE of Montañana, Gámez and Puerta (CAEPIA 2026), run through the authors' C++ library
 * (BayesNet, https://github.com/Doctorado-ML/BayesNet) with its default hyperparameters.
 *
 * The data must be nominal (for instance, the output of a discretization filter). The training
 * fold is sent to an external process that fits the model and then answers one query per test
 * instance with its class posterior. A missing value is one more value of the attribute when the
 * training fold has missing values there; otherwise a missing test value takes the training mode.
 *
 * The path of the executable is read from the system property {@code boostaode.bin}.
 *
 * Protocol (little-endian int32 unless stated): d, m, c, the cardinality of the d attributes, the
 * m x d training values row by row and the m labels; the process answers 1 when fitted. Each query
 * sends q followed by q x d values and receives q x c doubles; q = 0 ends the process.
 */
public class ExternalBoostAODE extends AbstractClassifier {

    private static final long serialVersionUID = 1L;

    private transient Process proc;
    private transient DataOutputStream out;
    private transient DataInputStream in;
    private int d, c, classIdx;
    private int[] attIdx, card, mode;
    private boolean[] hasMissSlot;

    @Override
    public void buildClassifier(Instances data) throws Exception {
        close();
        classIdx = data.classIndex();
        d = data.numAttributes() - 1;
        c = data.numClasses();
        attIdx = new int[d];
        card = new int[d];
        mode = new int[d];
        hasMissSlot = new boolean[d];
        for (int a = 0, k = 0; a < data.numAttributes(); a++) {
            if (a == classIdx) continue;
            if (!data.attribute(a).isNominal())
                throw new IllegalArgumentException("ExternalBoostAODE needs nominal attributes: " + data.attribute(a).name());
            attIdx[k] = a;
            int[] freq = new int[data.attribute(a).numValues()];
            boolean miss = false;
            for (int i = 0; i < data.numInstances(); i++) {
                if (data.instance(i).isMissing(a)) miss = true;
                else freq[(int) data.instance(i).value(a)]++;
            }
            card[k] = freq.length + (miss ? 1 : 0);
            hasMissSlot[k] = miss;
            for (int v = 1; v < freq.length; v++) if (freq[v] > freq[mode[k]]) mode[k] = v;
            k++;
        }

        String bin = System.getProperty("boostaode.bin");
        if (bin == null) throw new IllegalStateException("set -Dboostaode.bin to the BoostAODE server executable");
        proc = new ProcessBuilder(bin).redirectError(ProcessBuilder.Redirect.INHERIT).start();
        out = new DataOutputStream(new BufferedOutputStream(proc.getOutputStream(), 1 << 20));
        in = new DataInputStream(new BufferedInputStream(proc.getInputStream(), 1 << 16));

        int m = data.numInstances();
        writeInt(d); writeInt(m); writeInt(c);
        for (int k = 0; k < d; k++) writeInt(card[k]);
        for (int i = 0; i < m; i++) writeRow(data.instance(i));
        for (int i = 0; i < m; i++) writeInt((int) data.instance(i).classValue());
        out.flush();
        if (readInt() != 1) throw new IOException("BoostAODE server did not fit the model");
    }

    @Override
    public double[] distributionForInstance(Instance inst) throws Exception {
        writeInt(1);
        writeRow(inst);
        out.flush();
        double[] p = new double[c];
        byte[] b = new byte[8 * c];
        in.readFully(b);
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        for (int y = 0; y < c; y++) p[y] = bb.getDouble();
        return p;
    }

    private void writeRow(Instance inst) throws IOException {
        for (int k = 0; k < d; k++) {
            int a = attIdx[k];
            int v = !inst.isMissing(a) ? (int) inst.value(a) : hasMissSlot[k] ? card[k] - 1 : mode[k];
            writeInt(v);
        }
    }

    private void writeInt(int v) throws IOException {
        out.writeInt(Integer.reverseBytes(v));
    }

    private int readInt() throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    /** Ends the external process; called before a new fit and when the classifier is collected. */
    public void close() {
        if (proc == null) return;
        try {
            writeInt(0);
            out.flush();
        } catch (IOException ignored) {
        }
        proc.destroy();
        proc = null;
    }

    @SuppressWarnings("removal")
    @Override
    protected void finalize() {
        close();
    }
}
