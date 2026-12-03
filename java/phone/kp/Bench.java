package kp;

import java.io.IOException;
import java.io.InputStream;

/**
 * The benchmark: load the model and inputs, warm up, time every input several times,
 * optionally time each layer, and write a JSON results file that `keypadml report`
 * reads (format in docs/results-format.md). Pure CLDC 1.1: runs on phones and on desktop Java.
 */
public final class Bench {

    public interface Listener {
        /** Show progress. Never called while an input is being timed. */
        void progress(String what, int done, int total);

        /**
         * Called right after progress(), before timing resumes: return once the screen has
         * finished redrawing, so the redraw is not counted in the next timed run.
         */
        void settle();
    }

    /** During timed passes, the screen is updated at most this often (ms). */
    public static final long UPDATE_MS = 5000;

    /** Inputs per inference: the phone always runs one input at a time. */
    public static final int BATCH = 1;

    /** Version of the JSON results file (version 1 was the older plain-text file). */
    public static final int RESULTS_VERSION = 2;

    /** Largest relative difference to the PC's outputs that counts as the same result (report.py: PARITY_TOLERANCE). */
    static final float PARITY_OK = 1e-5f;

    // Settings from bench.cfg.
    public String name = "model";
    public String modelId = "";
    public int runs = 5;
    public int warmup = 1;
    public int profileReps = 0;
    public int maxOutputs = 100;
    /** How many parts each data file has in the jar (see Parts); 0 = the file is not there. */
    public int modelParts, inputsParts, refParts;
    /** Shape of one input without the batch dimension, e.g. {1, 28, 28}; null if unknown. */
    public int[] inputShape;
    /** "Try it" (export(photo=...)): photo pixels become inputs as (p / 255 - mean) / std; null = no Try it. */
    public float[] photoMean, photoStd;
    /** Digit models (photo=dict(..., digits=True)): pictures are prepared as MNIST digits (kp.Digits) first. */
    public boolean photoDigits;
    /** Save files in <card>/keypadml/<phone model>/ (export(phone_folder=True)), else next to it. */
    public boolean phoneFolder = true;

    /** After run(): the results file (JSON), and a few lines for the screen. */
    public String results;
    public String[] summary;

    /** Reads key=value lines. */
    public void configure(InputStream cfg) throws IOException {
        if (cfg == null) return;
        StringBuffer line = new StringBuffer();
        int c;
        while (true) {
            c = cfg.read();
            if (c == '\n' || c == -1) {
                setting(line.toString().trim());
                line.setLength(0);
                if (c == -1) break;
            } else if (c != '\r') {
                line.append((char) c);
            }
        }
        cfg.close();
    }

    private void setting(String line) {
        int eq = line.indexOf('=');
        if (eq <= 0 || line.startsWith("#")) return;
        String k = line.substring(0, eq).trim(), v = line.substring(eq + 1).trim();
        if (k.equals("name")) name = v;
        else if (k.equals("model_id")) modelId = v;
        else if (k.equals("runs")) runs = Math.max(1, Integer.parseInt(v));
        else if (k.equals("warmup")) warmup = Math.max(0, Integer.parseInt(v));
        else if (k.equals("profile_reps")) profileReps = Math.max(0, Integer.parseInt(v));
        else if (k.equals("max_outputs")) maxOutputs = Integer.parseInt(v);
        else if (k.equals("model_parts")) modelParts = Integer.parseInt(v);
        else if (k.equals("inputs_parts")) inputsParts = Integer.parseInt(v);
        else if (k.equals("ref_parts")) refParts = Integer.parseInt(v);
        else if (k.equals("input_shape")) inputShape = ints(v);
        else if (k.equals("photo_mean")) photoMean = floats(v);
        else if (k.equals("photo_std")) photoStd = floats(v);
        else if (k.equals("photo_digits")) photoDigits = v.equals("1");
        else if (k.equals("phone_folder")) phoneFolder = !v.equals("0");
    }

    /** The comma-separated items of a setting, trimmed. */
    private static String[] split(String v) {
        int count = 1;
        for (int i = 0; i < v.length(); i++) if (v.charAt(i) == ',') count++;
        String[] r = new String[count];
        int start = 0;
        for (int k = 0; k < count; k++) {
            int end = v.indexOf(',', start);
            if (end < 0) end = v.length();
            r[k] = v.substring(start, end).trim();
            start = end + 1;
        }
        return r;
    }

    private static float[] floats(String v) {
        String[] s = split(v);
        float[] r = new float[s.length];
        for (int k = 0; k < s.length; k++) r[k] = Float.parseFloat(s[k]);
        return r;
    }

    private static int[] ints(String v) {
        String[] s = split(v);
        int[] r = new int[s.length];
        for (int k = 0; k < s.length; k++) r[k] = Integer.parseInt(s[k]);
        return r;
    }

    // Kept after run() for the results page (ResultsCanvas).
    int n, labelled, correct, refAgree = -1;
    float refMaxRel = Float.NaN;
    long[][] times;
    int[] pred, labels;
    /** The test inputs, kept to draw them on the results page (until Try it needs the memory). */
    Inputs data;
    /** Per input: the best classes (up to 5) and their probabilities, for the results page. */
    int[][] topClass;
    float[][] topProb;
    private long[] layerMs;
    long loadMs, firstRun, totalLoaded, usedLoaded, modelBytes, modelMinBytes, medianMs, meanMs;

    /** Frees the test inputs (the results page then shows no pictures): Try it needs the memory. */
    void releaseInputs() {
        data = null;
    }

    /**
     * refIn may be null: then the phone cannot check its outputs against the PC's. The streams are
     * read one after another, each closed before the next is first read (Parts opens nothing sooner).
     */
    public void run(InputStream modelIn, InputStream inputsIn, InputStream refIn, Listener listener)
            throws IOException {
        Runtime rt = Runtime.getRuntime();
        rt.gc();
        long heapTotal = rt.totalMemory(), freeStart = rt.freeMemory();

        listener.progress("Loading model", 0, 1);
        long t0 = System.currentTimeMillis();
        Net net = new Net(modelIn);
        modelIn.close();
        loadMs = System.currentTimeMillis() - t0;
        data = new Inputs(inputsIn);
        inputsIn.close();
        if (data.size != net.inputSize) {
            throw new IOException("inputs have " + data.size + " values, model expects " + net.inputSize);
        }
        rt.gc();
        long freeLoaded = rt.freeMemory();
        totalLoaded = rt.totalMemory();
        usedLoaded = totalLoaded - freeLoaded;
        // Heap taken by the model + inputs: growth of the *used* heap (some VMs grow the heap itself).
        modelBytes = (totalLoaded - freeLoaded) - (heapTotal - freeStart);
        // What the model + inputs need at the very least (weights and buffers are float arrays).
        // Growth below this is not the model's size.
        modelMinBytes = 4L * (net.paramCount + net.bufferFloats) + data.bytes();

        // Optional reference from the PC (ref.bin): top-1 per input, and all outputs if small.
        int[] refTop1 = null;
        float[] refOut = null;
        if (refIn != null) {
            java.io.DataInputStream d = new java.io.DataInputStream(refIn);
            if (d.readInt() == 0x52425231) {          // "RBR1"
                int rn = d.readInt(), rk = d.readInt();
                boolean rfull = d.readByte() == 1;
                if (rn == data.count && rk == net.outputSize) {
                    refTop1 = new int[rn];
                    for (int i = 0; i < rn; i++) refTop1[i] = d.readInt();
                    if (rfull) {
                        refOut = new float[rn * rk];
                        for (int i = 0; i < refOut.length; i++) refOut[i] = d.readFloat();
                    }
                }
            }
            refIn.close();
        }
        float maxDiff = 0f, maxRef = 0f;

        float[] x = net.input();          // inputs go straight into the network: no extra copy
        n = data.count;
        labels = data.labels;
        firstRun = -1;
        update(listener, rt, "Warm-up", 0, warmup);
        for (int w = 0; w < warmup; w++) {
            data.get(0, x);
            long s = System.currentTimeMillis();
            net.run(x);
            long dt = System.currentTimeMillis() - s;
            if (firstRun < 0) firstRun = dt;
        }

        times = new long[n][runs];
        pred = new int[n];
        int k5 = Math.min(5, net.outputSize);
        topClass = new int[n][k5];
        topProb = new float[n][k5];
        if (refTop1 != null) refAgree = 0;
        StringBuffer outs = new StringBuffer();
        boolean full = net.outputSize <= maxOutputs;
        int total = runs * n, done = 0;
        long lastUpdate = 0;
        for (int r = 0; r < runs; r++) {
            for (int i = 0; i < n; i++) {
                // Screen updates happen only here, between timed runs, and are waited for:
                // a redraw running in the background would otherwise be timed with the model.
                if (i == 0 || System.currentTimeMillis() - lastUpdate >= UPDATE_MS) {
                    update(listener, rt, "Running", done, total);
                    lastUpdate = System.currentTimeMillis();
                }
                data.get(i, x);
                long s = System.currentTimeMillis();
                float[] y = net.run(x);
                long dt = System.currentTimeMillis() - s;
                times[i][r] = dt;
                if (firstRun < 0) firstRun = dt;
                if (r == 0) {
                    pred[i] = argmax(y, net.outputSize);
                    top(y, net.outputSize, topClass[i], topProb[i]);
                    appendOutputs(outs, i, y, net.outputSize, full);
                    if (refTop1 != null && pred[i] == refTop1[i]) refAgree++;
                    if (refOut != null) {
                        int base = i * net.outputSize;
                        for (int j = 0; j < net.outputSize; j++) {
                            float ref = refOut[base + j];
                            float diff = Math.abs(y[j] - ref);
                            if (diff > maxDiff) maxDiff = diff;
                            if (Math.abs(ref) > maxRef) maxRef = Math.abs(ref);
                        }
                    }
                }
                done++;
            }
        }

        if (refOut != null) refMaxRel = maxDiff / Math.max(maxRef, 1e-12f);
        layerMs = new long[net.opCount];
        if (profileReps > 0) {
            update(listener, rt, "Timing layers", 0, 1);
            data.get(0, x);
            net.runProfiled(x, profileReps, layerMs);
        }
        rt.gc();
        long freeEnd = rt.freeMemory();
        listener.progress("Done", 1, 1);
        // The weights, buffers and the PC's outputs are not needed any more: let the results text use their memory.
        int paramCount = net.paramCount, outputSize = net.outputSize, opCount = net.opCount;
        String[] opName = net.opName;
        int[] opCode = net.opCode;
        net = null;
        x = null;
        refOut = null;
        refTop1 = null;

        // ---- results file (JSON, docs/results-format.md) ----
        StringBuffer sb = new StringBuffer(1500 + 100 * opCount + n * (24 + 8 * runs) + outs.length());
        sb.append("{\n");
        jv(sb, "format", "keypadml-results");
        jn(sb, "version", RESULTS_VERSION);
        jv(sb, "name", name);
        jv(sb, "model_id", modelId);
        jv(sb, "platform", System.getProperty("microedition.platform"));
        jv(sb, "configuration", System.getProperty("microedition.configuration"));
        jv(sb, "profiles", System.getProperty("microedition.profiles"));
        jv(sb, "java_vm", System.getProperty("java.vm.name"));
        jn(sb, "heap_total", heapTotal);
        jn(sb, "heap_free_start", freeStart);
        jn(sb, "heap_free_loaded", freeLoaded);
        jn(sb, "heap_free_end", freeEnd);
        jn(sb, "heap_total_loaded", totalLoaded);
        jn(sb, "heap_model_bytes", modelBytes);
        jn(sb, "heap_model_min_bytes", modelMinBytes);
        jn(sb, "params", paramCount);
        jn(sb, "load_ms", loadMs);
        jn(sb, "first_run_ms", firstRun);
        jn(sb, "n_inputs", n);
        jn(sb, "runs", runs);
        jn(sb, "warmup", warmup);
        jn(sb, "profile_reps", profileReps);
        jn(sb, "output_size", outputSize);
        key(sb, "input_shape");
        sb.append('[');
        for (int i = 0; inputShape != null && i < inputShape.length; i++) sb.append(i > 0 ? "," : "").append(inputShape[i]);
        sb.append("],\n");
        jn(sb, "batch_size", BATCH);
        jv(sb, "outputs", full ? "full" : "top5");
        key(sb, "ref_agree");
        if (refAgree < 0) sb.append("null"); else sb.append(refAgree);
        sb.append(",\n");
        key(sb, "ref_max_rel_diff");
        num(sb, refMaxRel);
        sb.append(",\n");
        jv(sb, "timing", "isolated");
        jv(sb, "loader", "parts");
        jn(sb, "screen_updates", screenUpdates);
        key(sb, "labels");
        sb.append('[');
        for (int i = 0; i < n; i++) sb.append(i > 0 ? "," : "").append(data.labels[i]);
        sb.append("],\n");
        key(sb, "preds");
        sb.append('[');
        for (int i = 0; i < n; i++) sb.append(i > 0 ? "," : "").append(pred[i]);
        sb.append("],\n");
        key(sb, "times_ms");
        sb.append("[\n");
        for (int i = 0; i < n; i++) {
            sb.append('[');
            for (int r = 0; r < runs; r++) sb.append(r > 0 ? "," : "").append(times[i][r]);
            sb.append(i < n - 1 ? "],\n" : "]\n");
        }
        sb.append("],\n");
        key(sb, full ? "output_values" : "output_top5");
        sb.append("[\n").append(outs).append(n > 0 ? "\n],\n" : "],\n");
        outs = null;                // free the memory before the text is copied into the results string
        key(sb, "layers");
        sb.append("[\n");
        if (profileReps > 0) {
            for (int k = 0; k < opCount; k++) {
                sb.append("{\"index\":").append(k).append(",\"name\":");
                str(sb, opName[k]);
                sb.append(",\"kind\":");
                str(sb, Net.kind(opCode[k]));
                sb.append(",\"ms_total\":").append(layerMs[k]).append(",\"reps\":").append(profileReps)
                  .append(k < opCount - 1 ? "},\n" : "}\n");
            }
        }
        sb.append("],\n");
        sb.append("\"complete\": true\n}\n");
        results = sb.toString();

        // ---- summary for the screen ----
        labelled = 0;
        correct = 0;
        for (int i = 0; i < n; i++) {
            if (data.labels[i] >= 0) {
                labelled++;
                if (pred[i] == data.labels[i]) correct++;
            }
        }
        long[] med = new long[n];
        long sum = 0;
        for (int i = 0; i < n; i++) {
            med[i] = median(times[i]);
            for (int r = 0; r < runs; r++) sum += times[i][r];
        }
        medianMs = median(med);
        meanMs = sum / Math.max(1, total);
        summary = new String[] {
            name,
            "Input " + shapeText() + ", batch " + BATCH,
            labelled > 0 ? "Top-1: " + correct + "/" + labelled + " (" + percent(correct, labelled) + ")"
                         : "No labels: accuracy not computed",
            "Median: " + medianMs + " ms per input",
            "Mean: " + meanMs + " ms (" + n + " inputs x " + runs + " runs)",
            "First run: " + firstRun + " ms, load: " + loadMs + " ms",
            memoryLine(),
            parityLine(),
        };
    }

    /** True if the heap grew by at least what the model + inputs must take. */
    public boolean memoryMeasured() {
        return modelBytes >= modelMinBytes;
    }

    /** "3x32x32" (from bench.cfg), or the number of values per input when the shape is unknown. */
    String shapeText() {
        if (inputShape == null) return data != null ? String.valueOf(data.size) : "?";
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < inputShape.length; i++) sb.append(i > 0 ? "x" : "").append(inputShape[i]);
        return sb.toString();
    }

    String memoryLine() {
        return memoryText(false);
    }

    /** The memory line: long for the main screen, short for the results page. */
    String memoryText(boolean small) {
        if (memoryMeasured()) {
            return small ? "Heap " + totalLoaded / 1024 + " KB, model " + modelBytes / 1024 + " KB"
                         : "Model + inputs: " + modelBytes / 1024 + " KB (heap " + totalLoaded / 1024 + " KB)";
        }
        if (usedLoaded >= modelMinBytes) {
            return small ? "Heap in use " + usedLoaded / 1024 + " of " + totalLoaded / 1024 + " KB"
                         : "Heap in use: " + usedLoaded / 1024 + " of " + totalLoaded / 1024 + " KB (model + inputs + app)";
        }
        return small ? "Heap " + totalLoaded / 1024 + " KB, model needs >= " + modelMinBytes / 1024 + " KB"
                     : "Model + inputs: at least " + modelMinBytes / 1024 + " KB (phone's heap figures unreliable)";
    }

    private int screenUpdates;

    /** A screen update outside the timed region: show it, wait for the redraw, collect garbage. */
    private void update(Listener listener, Runtime rt, String what, int done, int total) {
        listener.progress(what, done, total);
        listener.settle();
        rt.gc();
        screenUpdates++;
    }

    String parityLine() {
        if (refAgree < 0) return "No PC reference in this jar";
        String line = "Same top-1 as PC: " + refAgree + "/" + n;
        if (refMaxRel == refMaxRel) {
            line += ", max diff " + refMaxRel + (refMaxRel <= PARITY_OK ? " OK" : " CHECK");
        }
        return line;
    }

    // ---- JSON writing (ASCII only, so the file is the same in any phone encoding) ----

    private static void key(StringBuffer sb, String k) {
        sb.append('"').append(k).append("\": ");
    }

    private static void jv(StringBuffer sb, String k, String v) {
        key(sb, k);
        str(sb, v);
        sb.append(",\n");
    }

    private static void jn(StringBuffer sb, String k, long v) {
        key(sb, k);
        sb.append(v).append(",\n");
    }

    /** A JSON string, or null. */
    static void str(StringBuffer sb, String v) {
        if (v == null) {
            sb.append("null");
            return;
        }
        sb.append('"');
        for (int i = 0; i < v.length(); i++) {
            char c = v.charAt(i);
            if (c == '"' || c == '\\') {
                sb.append('\\').append(c);
            } else if (c < 0x20 || c > 0x7E) {
                String hex = Integer.toHexString(c);
                sb.append("\\u");
                for (int k = hex.length(); k < 4; k++) sb.append('0');
                sb.append(hex);
            } else {
                sb.append(c);
            }
        }
        sb.append('"');
    }

    /** A JSON number; NaN and infinities (not allowed in JSON) become null. */
    static void num(StringBuffer sb, float v) {
        if (v != v || Float.isInfinite(v)) sb.append("null");
        else sb.append(v);
    }

    /** One line of output_values ([v0,...]) or output_top5 ([[class,value],...]). */
    private static void appendOutputs(StringBuffer sb, int i, float[] y, int n, boolean full) {
        if (i > 0) sb.append(",\n");
        sb.append('[');
        if (full) {
            for (int j = 0; j < n; j++) {
                if (j > 0) sb.append(',');
                num(sb, y[j]);
            }
        } else {
            boolean[] used = new boolean[n];
            for (int t = 0; t < Math.min(5, n); t++) {
                int best = -1;
                for (int j = 0; j < n; j++) {
                    if (!used[j] && (best < 0 || y[j] > y[best])) best = j;
                }
                used[best] = true;
                if (t > 0) sb.append(',');
                sb.append('[').append(best).append(',');
                num(sb, y[best]);
                sb.append(']');
            }
        }
        sb.append(']');
    }

    /**
     * The k best classes and their probabilities. Outputs that already are probabilities (all in
     * [0, 1], summing to 1) are used as they are; anything else (logits, log-softmax) goes through
     * a softmax, which gives the same probabilities for log-softmax outputs.
     */
    static void top(float[] y, int n, int[] cls, float[] prob) {
        float max = -Float.MAX_VALUE, sum = 0f;
        boolean probs = true;
        for (int j = 0; j < n; j++) {
            if (y[j] > max) max = y[j];
            if (y[j] < 0f || y[j] > 1.0001f || y[j] != y[j]) probs = false;
            sum += y[j];
        }
        if (Math.abs(sum - 1f) > 1e-3f) probs = false;
        double z = 0;
        if (!probs) for (int j = 0; j < n; j++) z += MathX.exp(y[j] - max);
        boolean[] used = new boolean[n];
        for (int t = 0; t < cls.length; t++) {
            int best = -1;
            for (int j = 0; j < n; j++) if (!used[j] && (best < 0 || y[j] > y[best])) best = j;
            used[best] = true;
            cls[t] = best;
            prob[t] = probs ? y[best] : (float) (MathX.exp(y[best] - max) / z);
        }
    }

    static int argmax(float[] y, int n) {
        int best = 0;
        for (int j = 1; j < n; j++) if (y[j] > y[best]) best = j;
        return best;
    }

    static long median(long[] v) {
        long[] a = new long[v.length];
        System.arraycopy(v, 0, a, 0, v.length);
        for (int i = 1; i < a.length; i++) {
            long x = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > x) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = x;
        }
        int m = a.length / 2;
        return a.length % 2 == 1 ? a[m] : (a[m - 1] + a[m]) / 2;
    }

    static String percent(int a, int b) {
        int tenths = (int) ((a * 1000L + b / 2) / b);
        return tenths / 10 + "." + tenths % 10 + "%";
    }
}
