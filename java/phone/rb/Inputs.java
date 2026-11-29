package rb;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/**
 * The test inputs embedded in the jar (inputs.bin, see retrobench/serialize.py).
 * Stored as float32, or as uint8 with a per-channel scale and offset to keep the jar small.
 */
public final class Inputs {

    public static final int MAGIC = 0x52424931;   // "RBI1"

    public final int count, size, channels;
    public final int[] labels;                    // -1 = no label
    private final float[] f32;
    private final byte[] u8;
    private final float[] scale, offset;

    public Inputs(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        if (in.readInt() != MAGIC) throw new IOException("inputs.bin: not a retrobench input file");
        if (in.readInt() != 1) throw new IOException("inputs.bin: unsupported version");
        count = in.readInt();
        size = in.readInt();
        channels = in.readInt();
        int dtype = in.readByte();
        if (dtype == 1) {
            scale = new float[channels];
            offset = new float[channels];
            for (int c = 0; c < channels; c++) scale[c] = in.readFloat();
            for (int c = 0; c < channels; c++) offset[c] = in.readFloat();
            u8 = new byte[count * size];
            in.readFully(u8);
            f32 = null;
        } else if (dtype == 0) {
            scale = offset = null;
            u8 = null;
            f32 = new float[count * size];
            for (int i = 0; i < f32.length; i++) f32[i] = in.readFloat();
        } else {
            throw new IOException("inputs.bin: unknown data type " + dtype);
        }
        labels = new int[count];
        for (int i = 0; i < count; i++) labels[i] = in.readInt();
    }

    /** Bytes of heap the stored inputs take. */
    public long bytes() {
        return u8 != null ? u8.length : 4L * f32.length;
    }

    /**
     * Draws input i, a (c, h, w) image, into argb as a tw x th picture (nearest pixel).
     * Three or more channels show as RGB from the first three, fewer as grey from the first.
     * uint8 inputs keep their stored 0-255 levels; float32 inputs are stretched to their own
     * minimum and maximum.
     */
    public void thumbnail(int i, int c, int h, int w, int tw, int th, int[] argb) {
        int plane = h * w;
        int base = i * size;
        int shown = c >= 3 ? 3 : 1;
        float lo = 0f, span = 1f;
        if (f32 != null) {
            lo = Float.MAX_VALUE;
            float hi = -Float.MAX_VALUE;
            for (int j = 0; j < shown * plane; j++) {
                float v = f32[base + j];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            span = hi > lo ? hi - lo : 1f;
        }
        for (int y = 0; y < th; y++) {
            int sy = y * h / th;
            for (int x = 0; x < tw; x++) {
                int src = base + sy * w + x * w / tw;
                int r = level(src, lo, span);
                int g = shown == 3 ? level(src + plane, lo, span) : r;
                int b = shown == 3 ? level(src + 2 * plane, lo, span) : r;
                argb[y * tw + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
    }

    private int level(int j, float lo, float span) {
        if (u8 != null) return u8[j] & 0xFF;
        int v = (int) ((f32[j] - lo) / span * 255f + 0.5f);
        return v < 0 ? 0 : (v > 255 ? 255 : v);
    }

    /** Copies input i (as floats) into dst. */
    public void get(int i, float[] dst) {
        int base = i * size;
        if (f32 != null) {
            System.arraycopy(f32, base, dst, 0, size);
            return;
        }
        int per = size / channels;
        for (int j = 0; j < size; j++) {
            int c = j / per;
            dst[j] = (u8[base + j] & 0xFF) * scale[c] + offset[c];
        }
    }
}
