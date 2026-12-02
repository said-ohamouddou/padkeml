package rb;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/**
 * "Try it" preprocessing: a picture becomes the model's input exactly as retrobench.prepare_photo
 * does on the PC (src/retrobench/photo.py). Pure CLDC, so the PC can check it (rb.desktop.PhotoRun).
 */
public final class Photo {

    /** The picture, one row at a time: only one row of it is ever copied. */
    public interface Rows {
        /** Fills argb[0..width) with row y of the picture (0xAARRGGBB). */
        void row(int y, int[] argb);
    }

    private Photo() { }

    /** The centred part of a srcW x srcH picture with the input's aspect ratio: {left, top, width, height}. */
    public static int[] cropBox(int srcW, int srcH, int h, int w) {
        int cw, ch;
        if ((long) srcW * h > (long) srcH * w) {
            cw = (int) ((long) srcH * w / h);
            ch = srcH;
        } else {
            cw = srcW;
            ch = (int) ((long) srcW * h / w);
        }
        cw = Math.max(cw, 1);
        ch = Math.max(ch, 1);
        return new int[] {(srcW - cw) / 2, (srcH - ch) / 2, cw, ch};
    }

    /**
     * Writes the (c, h, w) input into out[0 .. c*h*w): the crop box of the picture, each input pixel
     * the average (rounded down) of its box of picture pixels (at least one, so small pictures are
     * enlarged), grey for c = 1, then (pixel / 255 - mean) / std. Memory: one picture row and
     * three rows of sums, whatever the sizes.
     */
    public static void prepare(Rows src, int srcW, int srcH, int c, int h, int w, float[] mean, float[] std,
                               float[] out) {
        int[] box = cropBox(srcW, srcH, h, w);
        int left = box[0], top = box[1], cw = box[2], ch = box[3];
        int[] x0 = new int[w], x1 = new int[w];
        for (int t = 0; t < w; t++) {
            x0[t] = (int) ((long) t * cw / w);
            x1[t] = Math.max(x0[t] + 1, (int) ((long) (t + 1) * cw / w));
        }
        float[] mul = new float[c], add = new float[c];
        for (int k = 0; k < c; k++) {
            mul[k] = 1f / (255f * std[k]);
            add[k] = mean[k] / std[k];
        }
        int[] row = new int[srcW];
        int[] rs = new int[w], gs = new int[w], bs = new int[w];
        int plane = h * w;
        for (int ty = 0; ty < h; ty++) {
            int y0 = (int) ((long) ty * ch / h), y1 = Math.max(y0 + 1, (int) ((long) (ty + 1) * ch / h));
            for (int t = 0; t < w; t++) rs[t] = gs[t] = bs[t] = 0;
            for (int y = y0; y < y1; y++) {
                src.row(top + y, row);
                for (int t = 0; t < w; t++) {
                    int r = 0, g = 0, b = 0;
                    for (int x = left + x0[t], end = left + x1[t]; x < end; x++) {
                        int p = row[x];
                        r += (p >> 16) & 255;
                        g += (p >> 8) & 255;
                        b += p & 255;
                    }
                    rs[t] += r;
                    gs[t] += g;
                    bs[t] += b;
                }
            }
            int o = ty * w;
            for (int t = 0; t < w; t++) {
                int n = (y1 - y0) * (x1[t] - x0[t]);
                int r = rs[t] / n, g = gs[t] / n, b = bs[t] / n;
                if (c == 1) {
                    out[o + t] = ((r * 299 + g * 587 + b * 114) / 1000) * mul[0] - add[0];
                } else {
                    out[o + t] = r * mul[0] - add[0];
                    out[plane + o + t] = g * mul[1] - add[1];
                    out[2 * plane + o + t] = b * mul[2] - add[2];
                }
            }
        }
    }

    /**
     * What the network sees, converted back to colours for the screen: at most maxSide x maxSide with
     * the input's aspect ratio (nearest pixel); size receives {width, height}.
     */
    public static int[] picture(float[] in, int c, int h, int w, float[] mean, float[] std, int maxSide, int[] size) {
        int tw = Math.min(w, maxSide), th = Math.min(h, maxSide);
        if (h > w) tw = Math.max(1, w * th / h);
        else if (w > h) th = Math.max(1, h * tw / w);
        int[] argb = new int[tw * th];
        int plane = h * w;
        for (int y = 0; y < th; y++) {
            for (int x = 0; x < tw; x++) {
                int src = (y * h / th) * w + x * w / tw, p = 0xFF000000;
                for (int k = 0; k < 3; k++) {
                    int ch = c == 1 ? 0 : k;
                    int v = (int) ((in[ch * plane + src] * std[ch] + mean[ch]) * 255f + 0.5f);
                    p |= Math.max(0, Math.min(255, v)) << (16 - 8 * k);
                }
                argb[y * tw + x] = p;
            }
        }
        size[0] = tw;
        size[1] = th;
        return argb;
    }

    /**
     * Width and height from a JPEG or PNG header, without decoding the picture: {w, h}, or null if
     * the stream is neither (or the header is damaged). Reads only up to the size, then stops.
     */
    public static int[] size(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        int a = in.read(), b = in.read();
        if (a == 0x89 && b == 'P') {                            // PNG: signature, then the IHDR chunk
            in.readFully(new byte[14]);                         // rest of the signature, chunk length and type
            return new int[] {in.readInt(), in.readInt()};
        }
        if (a != 0xFF || b != 0xD8) return null;                // not JPEG either
        while (true) {                                          // JPEG: walk the segments to a frame header
            int m = in.read();
            while (m == 0xFF) m = in.read();                    // fill bytes
            if (m < 0) return null;
            if (m == 0xD8 || (m >= 0xD0 && m <= 0xD7) || m == 0x01) continue;     // markers without a length
            int len = in.readUnsignedShort();
            boolean frame = m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC;
            if (frame) {
                in.readUnsignedByte();                          // precision
                int h = in.readUnsignedShort(), w = in.readUnsignedShort();
                return new int[] {w, h};
            }
            if (m == 0xD9 || m == 0xDA || len < 2) return null; // end, or image data before any frame header
            skip(in, len - 2);
            if (in.read() != 0xFF) return null;                 // next marker must follow
        }
    }

    private static void skip(DataInputStream in, int n) throws IOException {
        while (n > 0) {
            long s = in.skip(n);
            if (s <= 0) {
                if (in.read() < 0) throw new IOException("end of file in a JPEG header");
                s = 1;
            }
            n -= (int) s;
        }
    }
}
