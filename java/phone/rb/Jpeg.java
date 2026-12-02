package rb;

import java.io.IOException;
import java.io.InputStream;

/**
 * A baseline JPEG decoder that shrinks while it decodes, for photos far bigger than the phone's
 * memory: each 8x8 block is turned straight into an n x n block (n = 8, 4, 2 or 1: full, 1/2, 1/4
 * or 1/8 size) and only one row of blocks is held at a time. A 5-megapixel photo read at 1/8 needs
 * a few KB instead of 20 MB. Rows come out top to bottom through Photo.Rows (rows must be asked
 * for in increasing order). Also finds the small thumbnail that cameras put in the EXIF header.
 *
 * Baseline and extended Huffman JPEGs, 1 (grey) or 3 (YCbCr, or RGB) components, any sampling
 * factors, restart markers. Progressive, arithmetic-coded, 12-bit and CMYK files are refused with
 * an IOException. Pure CLDC 1.1: the PC tests it (rb.desktop.PhotoRun).
 */
public final class Jpeg implements Photo.Rows {

    /** Natural (row-major) index of the k-th coefficient in zig-zag order. */
    private static final int[] ZIGZAG = {
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
        21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53,
        60, 61, 54, 47, 55, 62, 63};

    /** Size of the photo, and of the decoded (shrunk) picture (set by start). */
    public final int fullWidth, fullHeight;
    public int width, height;
    /** The small JPEG thumbnail found in the EXIF header (usually 160x120), or null. */
    public final byte[] thumbnail;
    /** Why this file cannot be decoded (progressive, ...), or null: start() then throws it. */
    public final String problem;

    private final InputStream in;
    private final byte[] buf = new byte[2048];
    private int pos, lim;

    private int n;                           // output pixels per block side (start)
    private final int[][] quant = new int[4][];
    private final Huffman[] dcTables = new Huffman[4], acTables = new Huffman[4];
    private int restartInterval;
    private boolean rgb;                     // Adobe transform 0: the 3 components are R, G, B

    private int components;
    private int[] compId, hs, vs, tq, td, ta;
    private int hmax, vmax, mcusX;
    private int[] pred;

    private int[][] plane;                   // per component: one row of blocks, decoded
    private int[] planeW;
    private int mcuRow = -1, rowsPerMcu, mcusDone;

    private int bitBuf, bitCnt;
    private boolean marker;                  // a marker was met inside the data

    private final int[] coef = new int[64];
    private final boolean[] used = new boolean[64];
    /** The n-point inverse DCT in fixed point (FRAC fractional bits): old phones have no floating-point unit. */
    private static final int FRAC = 12;
    private int[] cos, tmp;

    /** Reads the headers, then decodes at 1/scale (1, 2, 4 or 8). */
    public Jpeg(InputStream in, int scale) throws IOException {
        this(in);
        start(scale);
    }

    /**
     * Reads the headers up to the image data: the photo's size, the EXIF thumbnail and what the
     * decoder needs. A file the decoder cannot read (progressive...) still gives its size and
     * thumbnail; start() then throws the reason. One pass: the caller may stop here (to use the
     * thumbnail) or call start() and decode from the same stream.
     */
    public Jpeg(InputStream in) throws IOException {
        this.in = in;
        if (u8() != 0xFF || u8() != 0xD8) throw new IOException("not a JPEG file");
        int w = 0, h = 0;
        boolean frame = false;
        byte[] thumb = null;
        String why = null;
        while (true) {
            int m = nextMarker();
            if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
                if (m == 0xC2 || m == 0xC6 || m == 0xCA) {
                    why = "progressive JPEG (not supported: save the photo as baseline JPEG)";
                } else if (m != 0xC0 && m != 0xC1) {
                    why = "this kind of JPEG (marker " + Integer.toHexString(m) + ") is not supported";
                }
                int[] wh = frame();
                w = wh[0];
                h = wh[1];
                frame = true;
            } else if (m == 0xC4) {
                huffmanTables();
            } else if (m == 0xDB) {
                quantTables();
            } else if (m == 0xDD) {
                u16();
                restartInterval = u16();
            } else if (m == 0xEE) {
                adobe();
            } else if (m == 0xE1 && thumb == null) {
                byte[] seg = new byte[u16() - 2];
                for (int i = 0; i < seg.length; i++) {
                    int b = u8();
                    if (b < 0) throw new IOException("JPEG: end of file in a header");
                    seg[i] = (byte) b;
                }
                thumb = thumbnailFromExif(seg);
            } else if (m == 0xDA) {
                if (!frame) throw new IOException("JPEG image data before its frame header");
                if (why == null) scanHeader();
                break;
            } else if (m == 0xD9) {
                throw new IOException("JPEG file without image data");
            } else if (m >= 0xD0 && m <= 0xD8 || m == 0x01) {
                // no length
            } else {
                skip(u16() - 2);
            }
        }
        fullWidth = w;
        fullHeight = h;
        thumbnail = thumb;
        problem = why;
    }

    /** Prepares to decode at 1/scale (1, 2, 4 or 8): the picture is width x height. */
    public void start(int scale) throws IOException {
        if (scale != 1 && scale != 2 && scale != 4 && scale != 8) throw new IllegalArgumentException("scale " + scale);
        if (problem != null) throw new IOException(problem);
        n = 8 / scale;
        width = (fullWidth * n + 7) / 8;
        height = (fullHeight * n + 7) / 8;
        cos = new int[n * n];
        tmp = new int[n * n];
        for (int x = 0; x < n; x++) {
            for (int u = 0; u < n; u++) {
                double c = u == 0 ? Math.sqrt(0.5) : 1.0;
                double v = 0.5 * c * Math.cos((2 * x + 1) * u * Math.PI / (2 * n)) * (1 << FRAC);
                cos[x * n + u] = (int) Math.floor(v + 0.5);
            }
        }
        for (int z = 0; z < 64; z++) used[z] = z / 8 < n && z % 8 < n;
        rowsPerMcu = vmax * n;
        plane = new int[components][];
        planeW = new int[components];
        for (int c = 0; c < components; c++) {
            planeW[c] = mcusX * hs[c] * n;
            plane[c] = new int[planeW[c] * vs[c] * n];
        }
    }

    /** Bytes of memory the decoder holds for a photo of this size at this scale (an upper estimate). */
    public static long memory(int w, int scale) {
        int n = 8 / scale;
        long planeW = ((w + 15) / 8 + 2) * (long) n;              // a row of blocks, rounded up to whole MCUs
        return 3 * 4 * planeW * 2 * n + 4 * planeW + 8000;       // 3 planes up to 2 blocks high, a row, tables
    }

    // ---------------------------------------------------------------- Photo.Rows

    public void row(int y, int[] argb) {
        try {
            int want = y / rowsPerMcu;
            while (mcuRow < want) decodeMcuRow();
        } catch (IOException e) {
            throw new RuntimeException("JPEG: " + e.getMessage());
        }
        int yy = y % rowsPerMcu;
        if (components == 1) {
            int[] p = plane[0];
            int o = yy * planeW[0];
            for (int x = 0; x < width; x++) {
                int v = p[o + x];
                argb[x] = 0xFF000000 | (v << 16) | (v << 8) | v;
            }
            return;
        }
        int[] p0 = plane[0], p1 = plane[1], p2 = plane[2];
        int o0 = (yy * vs[0] / vmax) * planeW[0], o1 = (yy * vs[1] / vmax) * planeW[1], o2 = (yy * vs[2] / vmax) * planeW[2];
        for (int x = 0; x < width; x++) {
            int a = p0[o0 + x * hs[0] / hmax], b = p1[o1 + x * hs[1] / hmax], c = p2[o2 + x * hs[2] / hmax];
            int r, g, bl;
            if (rgb) {
                r = a;
                g = b;
                bl = c;
            } else {                                             // JFIF YCbCr, fixed point (16 bits)
                int cb = b - 128, cr = c - 128;
                r = a + ((91881 * cr + 32768) >> 16);
                g = a - ((22554 * cb + 46802 * cr + 32768) >> 16);
                bl = a + ((116130 * cb + 32768) >> 16);
            }
            argb[x] = 0xFF000000 | (clamp(r) << 16) | (clamp(g) << 8) | clamp(bl);
        }
    }

    private static int clamp(int v) {
        return v < 0 ? 0 : v > 255 ? 255 : v;
    }

    // ---------------------------------------------------------------- decoding

    private void decodeMcuRow() throws IOException {
        for (int mx = 0; mx < mcusX; mx++) {
            if (restartInterval > 0 && mcusDone > 0 && mcusDone % restartInterval == 0) restart();
            for (int c = 0; c < components; c++) {
                for (int by = 0; by < vs[c]; by++) {
                    for (int bx = 0; bx < hs[c]; bx++) {
                        block(c);
                        idct(plane[c], planeW[c], ((mx * hs[c]) + bx) * n, by * n);
                    }
                }
            }
            mcusDone++;
        }
        mcuRow++;
    }

    private void block(int c) throws IOException {
        int[] q = quant[tq[c]];
        if (q == null) throw new IOException("JPEG: missing quantisation table");
        for (int z = 0; z < 64; z++) if (used[z]) coef[z] = 0;
        int t = decode(dcTables[td[c]]);
        if (t > 0) pred[c] += extend(bits(t), t);
        coef[0] = pred[c] * q[0];
        Huffman ac = acTables[ta[c]];
        for (int k = 1; k < 64; ) {
            int rs = decode(ac), r = rs >> 4, s = rs & 15;
            if (s == 0) {
                if (r != 15) break;                              // end of block
                k += 16;
                continue;
            }
            k += r;
            if (k > 63) throw new IOException("JPEG: bad block data");
            int z = ZIGZAG[k], v = extend(bits(s), s);
            if (used[z]) coef[z] = v * q[z];
            k++;
        }
    }

    /** The n-point inverse DCT of the block's lowest n x n frequencies, into the plane at (x0, y0). */
    private void idct(int[] out, int stride, int x0, int y0) {
        if (n == 1) {
            out[y0 * stride + x0] = clamp((coef[0] + (coef[0] >= 0 ? 4 : -4)) / 8 + 128);
            return;
        }
        // Integers only: the first pass keeps FRAC fractional bits less (rounded), the second adds 128 and
        // rounds; sums stay below 2^29 for any 8-bit JPEG.
        final int half = 1 << (FRAC - 1), bias = (128 << FRAC) + half;
        for (int v = 0; v < n; v++) {
            for (int x = 0; x < n; x++) {
                int s = 0;
                for (int u = 0; u < n; u++) s += cos[x * n + u] * coef[v * 8 + u];
                tmp[v * n + x] = (s + half) >> FRAC;
            }
        }
        for (int y = 0; y < n; y++) {
            int o = (y0 + y) * stride + x0;
            for (int x = 0; x < n; x++) {
                int s = bias;
                for (int v = 0; v < n; v++) s += cos[y * n + v] * tmp[v * n + x];
                out[o + x] = clamp(s >> FRAC);
            }
        }
    }

    private void restart() throws IOException {
        bitBuf = 0;
        bitCnt = 0;
        if (!marker) {                                           // find the RSTn marker
            int b;
            do {
                b = u8();
                if (b < 0) throw new IOException("JPEG: end of file");
            } while (b != 0xFF);
            do {
                b = u8();
            } while (b == 0xFF);
        }
        marker = false;
        for (int c = 0; c < components; c++) pred[c] = 0;
    }

    private static int extend(int v, int s) {
        return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
    }

    private int bits(int k) throws IOException {
        while (bitCnt < k) {
            bitBuf = ((bitBuf & 0xFFFF) << 8) | dataByte();
            bitCnt += 8;
        }
        bitCnt -= k;
        return (bitBuf >> bitCnt) & ((1 << k) - 1);
    }

    private int dataByte() throws IOException {
        if (marker) return 0;
        int b = u8();
        if (b < 0) throw new IOException("JPEG: end of file in the image data");
        if (b == 0xFF) {
            int b2 = u8();
            while (b2 == 0xFF) b2 = u8();
            if (b2 == 0) return 0xFF;
            marker = true;                                       // RSTn or EOI: no more data until restart()
            return 0;
        }
        return b;
    }

    private int decode(Huffman t) throws IOException {
        if (t == null) throw new IOException("JPEG: missing Huffman table");
        while (bitCnt < 8) {
            bitBuf = ((bitBuf & 0xFFFF) << 8) | dataByte();
            bitCnt += 8;
        }
        int e = t.look[(bitBuf >> (bitCnt - 8)) & 255];
        if (e >= 0) {
            bitCnt -= e >> 8;
            return e & 255;
        }
        int code = bits(8);
        for (int l = 9; l <= 16; l++) {
            code = (code << 1) | bits(1);
            if (code <= t.maxCode[l]) return t.values[t.valPtr[l] + code - t.minCode[l]];
        }
        throw new IOException("JPEG: bad Huffman code");
    }

    // ---------------------------------------------------------------- headers

    private int[] frame() throws IOException {
        u16();
        if (u8() != 8) throw new IOException("12-bit JPEG (not supported)");
        int h = u16(), w = u16();
        components = u8();
        if (components != 1 && components != 3) {
            throw new IOException("JPEG with " + components + " colour components (only grey and colour are supported)");
        }
        if (w <= 0 || h <= 0) throw new IOException("JPEG without a size");
        compId = new int[components];
        hs = new int[components];
        vs = new int[components];
        tq = new int[components];
        td = new int[components];
        ta = new int[components];
        pred = new int[components];
        hmax = 1;
        vmax = 1;
        for (int c = 0; c < components; c++) {
            compId[c] = u8();
            int s = u8();
            hs[c] = Math.max(1, s >> 4);
            vs[c] = Math.max(1, s & 15);
            tq[c] = u8() & 3;
            hmax = Math.max(hmax, hs[c]);
            vmax = Math.max(vmax, vs[c]);
        }
        if (components == 1) {                                   // one component: one block per MCU
            hs[0] = vs[0] = hmax = vmax = 1;
        }
        mcusX = (w + 8 * hmax - 1) / (8 * hmax);
        if (components == 3 && compId[0] == 'R' && compId[1] == 'G' && compId[2] == 'B') rgb = true;
        return new int[] {w, h};
    }

    private void scanHeader() throws IOException {
        u16();
        int ns = u8();
        if (ns != components) throw new IOException("JPEG with separate scans per colour (not supported)");
        for (int i = 0; i < ns; i++) {
            int id = u8(), t = u8();
            int c = 0;
            while (c < components && compId[c] != id) c++;
            if (c == components) throw new IOException("JPEG: unknown component in the scan");
            td[c] = (t >> 4) & 3;
            ta[c] = t & 3;
        }
        skip(3);
    }

    private void huffmanTables() throws IOException {
        int len = u16() - 2;
        while (len > 0) {
            int tc = u8(), id = tc & 3;
            int[] counts = new int[17];
            int total = 0;
            for (int l = 1; l <= 16; l++) {
                counts[l] = u8();
                total += counts[l];
            }
            int[] values = new int[total];
            for (int i = 0; i < total; i++) values[i] = u8();
            Huffman t = new Huffman(counts, values);
            if ((tc >> 4) == 0) dcTables[id] = t;
            else acTables[id] = t;
            len -= 17 + total;
        }
    }

    private void quantTables() throws IOException {
        int len = u16() - 2;
        while (len > 0) {
            int pq = u8(), id = pq & 3;
            boolean wide = (pq >> 4) != 0;
            int[] q = new int[64];
            for (int k = 0; k < 64; k++) q[ZIGZAG[k]] = wide ? u16() : u8();
            quant[id] = q;
            len -= 1 + (wide ? 128 : 64);
        }
    }

    private void adobe() throws IOException {
        int len = u16() - 2;
        byte[] b = new byte[len];
        for (int i = 0; i < len; i++) b[i] = (byte) u8();
        if (len >= 12 && b[0] == 'A' && b[1] == 'd' && b[2] == 'o' && b[3] == 'b' && b[4] == 'e') rgb = b[11] == 0;
    }

    // ---------------------------------------------------------------- bytes

    private int u8() throws IOException {
        if (pos == lim) {
            lim = in.read(buf, 0, buf.length);
            pos = 0;
            if (lim <= 0) {
                lim = 0;
                return -1;
            }
        }
        return buf[pos++] & 255;
    }

    private int u16() throws IOException {
        int a = u8(), b = u8();
        if (b < 0) throw new IOException("JPEG: end of file in a header");
        return (a << 8) | b;
    }

    private void skip(int k) throws IOException {
        for (int i = 0; i < k; i++) if (u8() < 0) throw new IOException("JPEG: end of file in a header");
    }

    private int nextMarker() throws IOException {
        int b = u8();
        while (b >= 0 && b != 0xFF) b = u8();                    // tolerate junk between segments
        while (b == 0xFF) b = u8();
        if (b < 0) throw new IOException("JPEG: end of file before the image data");
        return b;
    }

    // ---------------------------------------------------------------- EXIF thumbnail

    /**
     * The JPEG thumbnail that cameras store in the EXIF header (usually 160x120), or null. Reads
     * only the header segments, never the photo itself.
     */
    public static byte[] exifThumbnail(InputStream in) throws IOException {
        return header(in, new int[2]);
    }

    /**
     * One pass over a JPEG's header: puts the photo's width and height into size (-1 if there is
     * no frame header) and returns the EXIF thumbnail, or null. Stops at the frame header: the
     * photo itself is never read.
     */
    public static byte[] header(InputStream in, int[] size) throws IOException {
        size[0] = size[1] = -1;
        if (in.read() != 0xFF || in.read() != 0xD8) return null;
        byte[] thumb = null;
        while (true) {
            int b = in.read();
            while (b == 0xFF) b = in.read();
            if (b < 0 || b == 0xDA || b == 0xD9) return thumb;      // image data or the end: no frame header
            int len = (in.read() << 8) | in.read();
            if (len < 2) return thumb;
            if (b >= 0xC0 && b <= 0xCF && b != 0xC4 && b != 0xC8 && b != 0xCC) {
                in.read();                                          // precision
                int h = (in.read() << 8) | in.read(), w = (in.read() << 8) | in.read();
                size[0] = w;
                size[1] = h;
                return thumb;
            }
            if (b != 0xE1 || thumb != null) {
                skipStream(in, len - 2);
                continue;
            }
            byte[] seg = new byte[len - 2];
            int got = 0;
            while (got < seg.length) {
                int r = in.read(seg, got, seg.length - got);
                if (r <= 0) return null;
                got += r;
            }
            thumb = thumbnailFromExif(seg);
        }
    }

    /** seg: an APP1 segment without its length. */
    static byte[] thumbnailFromExif(byte[] seg) {
        if (seg.length < 14 || seg[0] != 'E' || seg[1] != 'x' || seg[2] != 'i' || seg[3] != 'f') return null;
        int base = 6;                                            // the TIFF header follows "Exif\0\0"
        boolean le = seg[base] == 'I';
        try {
            int ifd0 = u32(seg, base + 4, le);
            int n0 = u16(seg, base + ifd0, le);
            int ifd1 = u32(seg, base + ifd0 + 2 + 12 * n0, le);
            if (ifd1 == 0) return null;
            int n1 = u16(seg, base + ifd1, le), off = -1, len = -1;
            for (int i = 0; i < n1; i++) {
                int e = base + ifd1 + 2 + 12 * i, tag = u16(seg, e, le);
                if (tag == 0x0201) off = u32(seg, e + 8, le);
                else if (tag == 0x0202) len = u32(seg, e + 8, le);
            }
            if (off <= 0 || len <= 4 || base + off + len > seg.length) return null;
            if ((seg[base + off] & 255) != 0xFF || (seg[base + off + 1] & 255) != 0xD8) return null;
            byte[] t = new byte[len];
            System.arraycopy(seg, base + off, t, 0, len);
            return t;
        } catch (ArrayIndexOutOfBoundsException e) {
            return null;                                         // a damaged header: no thumbnail
        }
    }

    private static int u16(byte[] b, int i, boolean le) {
        return le ? (b[i] & 255) | (b[i + 1] & 255) << 8 : (b[i] & 255) << 8 | (b[i + 1] & 255);
    }

    private static int u32(byte[] b, int i, boolean le) {
        return le ? u16(b, i, true) | u16(b, i + 2, true) << 16 : u16(b, i, false) << 16 | u16(b, i + 2, false);
    }

    private static void skipStream(InputStream in, int k) throws IOException {
        while (k > 0) {
            long s = in.skip(k);
            if (s <= 0) {
                if (in.read() < 0) throw new IOException("end of file in a JPEG header");
                s = 1;
            }
            k -= (int) s;
        }
    }

    /** A Huffman table with an 8-bit look-up for the short codes. */
    private static final class Huffman {
        final int[] look = new int[256], minCode = new int[17], maxCode = new int[18], valPtr = new int[17];
        final int[] values;

        Huffman(int[] counts, int[] values) {
            this.values = values;
            for (int i = 0; i < 256; i++) look[i] = -1;
            int code = 0, k = 0;
            for (int l = 1; l <= 16; l++) {
                valPtr[l] = k;
                minCode[l] = code;
                for (int i = 0; i < counts[l]; i++, k++, code++) {
                    if (l <= 8) {
                        int first = code << (8 - l), span = 1 << (8 - l);
                        for (int j = 0; j < span; j++) look[first + j] = (l << 8) | values[k];
                    }
                }
                maxCode[l] = counts[l] > 0 ? code - 1 : -1;
                code <<= 1;
            }
        }
    }
}
