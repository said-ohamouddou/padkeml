package rb;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/**
 * A neural network exported by retrobench, run as a list of operations over
 * preallocated buffers ("slots"). Tensors are flat float arrays in C,H,W order
 * (batch size 1). File format: see retrobench/serialize.py.
 */
public final class Net {

    public static final int MAGIC = 0x52424D31;   // "RBM1"
    public static final int VERSION = 1;

    public static final int CONV = 1, LINEAR = 2, AFFINE = 3, ACT = 4, MAXPOOL = 5, AVGPOOL = 6,
            ADAPTIVE_AVG = 7, ADAPTIVE_MAX = 8, ADD = 9, MUL = 10, CONCAT = 11, SOFTMAX = 12,
            LOGSOFTMAX = 13, SCALAR = 14;

    static final String[] KIND = {"?", "conv", "linear", "affine", "act", "maxpool", "avgpool",
            "adaptive_avg", "adaptive_max", "add", "mul", "concat", "softmax", "log_softmax", "scalar"};

    public final float[][] slots;
    public final int inputSlot, inputSize, outputSlot, outputSize;
    public final int opCount;
    public final String[] opName;
    public final int[] opCode;
    /** Number of weights (after dequantising), for the report. */
    public int paramCount;
    /** Floats in the activation buffers. */
    public long bufferFloats;

    private final int[][] ins;
    private final int[] out;
    private final int[][] ip;
    private final float[][] fp;
    private final float[][][] t;

    public Net(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        if (in.readInt() != MAGIC) throw new IOException("model.bin: not a retrobench model");
        int version = in.readInt();
        if (version != VERSION) throw new IOException("model.bin: format version " + version + " not supported");

        int nSlots = in.readInt();
        slots = new float[nSlots][];
        for (int i = 0; i < nSlots; i++) {
            slots[i] = new float[in.readInt()];
            bufferFloats += slots[i].length;
        }
        inputSlot = in.readInt();
        inputSize = in.readInt();
        outputSlot = in.readInt();
        outputSize = in.readInt();

        opCount = in.readInt();
        opName = new String[opCount];
        opCode = new int[opCount];
        ins = new int[opCount][];
        out = new int[opCount];
        ip = new int[opCount][];
        fp = new float[opCount][];
        t = new float[opCount][][];
        byte[] buf = new byte[4096];
        for (int k = 0; k < opCount; k++) {
            opCode[k] = in.readInt();
            opName[k] = in.readUTF();
            ins[k] = readInts(in);
            out[k] = in.readInt();
            ip[k] = readInts(in);
            int nf = in.readInt();
            fp[k] = new float[nf];
            for (int i = 0; i < nf; i++) fp[k][i] = in.readFloat();
            int nt = in.readInt();
            t[k] = new float[nt][];
            for (int i = 0; i < nt; i++) {
                t[k][i] = readTensor(in, buf);
                paramCount += t[k][i].length;
            }
        }
    }

    private static int[] readInts(DataInputStream in) throws IOException {
        int n = in.readInt();
        int[] a = new int[n];
        for (int i = 0; i < n; i++) a[i] = in.readInt();
        return a;
    }

    /** dtype 0: float32. dtype 1: int8 with one scale per channel (dequantised here). */
    private static float[] readTensor(DataInputStream in, byte[] buf) throws IOException {
        int dtype = in.readByte();
        int len = in.readInt();
        float[] v = new float[len];
        if (dtype == 0) {
            int i = 0;
            while (i < len) {
                int n = Math.min(buf.length / 4, len - i);
                in.readFully(buf, 0, n * 4);
                for (int j = 0, b = 0; j < n; j++, b += 4) {
                    v[i++] = Float.intBitsToFloat(((buf[b] & 0xFF) << 24) | ((buf[b + 1] & 0xFF) << 16)
                            | ((buf[b + 2] & 0xFF) << 8) | (buf[b + 3] & 0xFF));
                }
            }
        } else if (dtype == 1) {
            int nch = in.readInt();
            float[] scale = new float[nch];
            for (int c = 0; c < nch; c++) scale[c] = in.readFloat();
            int per = len / nch;
            int i = 0;
            while (i < len) {
                int n = Math.min(buf.length, len - i);
                in.readFully(buf, 0, n);
                for (int j = 0; j < n; j++, i++) v[i] = buf[j] * scale[i / per];
            }
        } else {
            throw new IOException("model.bin: unknown tensor type " + dtype);
        }
        return v;
    }

    public static String kind(int code) {
        return code > 0 && code < KIND.length ? KIND[code] : "?";
    }

    /**
     * The network's own input buffer. Writing an input straight into it saves a copy of the input
     * (which matters for big images); it must be filled again before every run, because later
     * layers may reuse it.
     */
    public float[] input() {
        return slots[inputSlot];
    }

    /** Runs the network. The result is the output slot itself: copy it if you keep it. */
    public float[] run(float[] input) {
        if (input != slots[inputSlot]) System.arraycopy(input, 0, slots[inputSlot], 0, inputSize);
        for (int k = 0; k < opCount; k++) exec(k);
        return slots[outputSlot];
    }

    /**
     * Runs the network once, timing each operation by repeating it reps times.
     * Adds the total milliseconds of the reps to msTotal[k].
     */
    public float[] runProfiled(float[] input, int reps, long[] msTotal) {
        if (input != slots[inputSlot]) System.arraycopy(input, 0, slots[inputSlot], 0, inputSize);
        for (int k = 0; k < opCount; k++) {
            exec(k);
            long t0 = System.currentTimeMillis();
            for (int r = 0; r < reps; r++) exec(k);     // ops are pure: repeating is harmless
            msTotal[k] += System.currentTimeMillis() - t0;
        }
        return slots[outputSlot];
    }

    private void exec(int k) {
        int[] p = ip[k];
        float[] f = fp[k];
        float[][] w = t[k];
        float[] o = slots[out[k]];
        float[] a = slots[ins[k][0]];
        switch (opCode[k]) {
            case CONV:
                Ops.conv(a, o, w[0], w[1], p);
                Ops.act(o, p[3] * p[4] * p[5], p[15], f[0], f[1]);
                break;
            case LINEAR:
                Ops.linear(a, o, w[0], w[1], p[0], p[1]);
                Ops.act(o, p[1], p[2], f[0], f[1]);
                break;
            case AFFINE:
                Ops.affine(a, o, w[0], w[1], p[0], p[1]);
                Ops.act(o, p[0] * p[1], p[2], f[0], f[1]);
                break;
            case ACT:
                if (a != o) System.arraycopy(a, 0, o, 0, p[0]);
                Ops.act(o, p[0], p[1], f[0], f[1]);
                break;
            case MAXPOOL:
                Ops.maxPool(a, o, p);
                break;
            case AVGPOOL:
                Ops.avgPool(a, o, p);
                break;
            case ADAPTIVE_AVG:
                Ops.adaptive(a, o, p, false);
                break;
            case ADAPTIVE_MAX:
                Ops.adaptive(a, o, p, true);
                break;
            case ADD:
                Ops.binary(a, slots[ins[k][1]], o, p, false);
                Ops.act(o, p[0], p[4], f[0], f[1]);
                break;
            case MUL:
                Ops.binary(a, slots[ins[k][1]], o, p, true);
                Ops.act(o, p[0], p[4], f[0], f[1]);
                break;
            case CONCAT: {
                int pos = 0;
                for (int i = 0; i < p[0]; i++) {
                    System.arraycopy(slots[ins[k][i]], 0, o, pos, p[1 + i]);
                    pos += p[1 + i];
                }
                break;
            }
            case SOFTMAX:
                Ops.softmax(a, o, p[0], false);
                break;
            case LOGSOFTMAX:
                Ops.softmax(a, o, p[0], true);
                break;
            case SCALAR:
                for (int i = 0; i < p[0]; i++) o[i] = a[i] * f[0] + f[1];
                Ops.act(o, p[0], p[1], f[2], f[3]);
                break;
            default:
                throw new IllegalStateException("unknown op " + opCode[k]);
        }
    }
}
