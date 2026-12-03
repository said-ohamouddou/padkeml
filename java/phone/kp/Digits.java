package kp;

/**
 * "Try it" for digit models (export(photo=dict(..., digits=True))): turns a grayscale picture of a
 * handwritten digit into the 28x28 input MNIST models expect, the way the MNIST images themselves
 * were made:
 *
 *   1. make it a white digit on a black background (invert if the background is light)
 *   2. even out uneven lighting (photos)
 *   3. find the digit's blobs (Otsu threshold), ignoring specks and edge clutter,
 *      crop to them, and thicken thin pen strokes to MNIST's stroke width
 *   4. scale it to fit a 20x20 box, keeping its aspect ratio
 *   5. paste into 28x28 so its centre of mass sits in the middle
 *
 * The same steps as TinySCAN (MIT licence, Said Ohamouddou). keypadml.prepare_photo(..., digits=True)
 * reproduces them on the PC. Plain CLDC 1.1, no UI classes, so the PC can check it (kp.desktop.PhotoRun).
 */
public final class Digits {

    /** Pictures are shrunk until their longer side is at most this many pixels. */
    public static final int MAX_SIDE = 240;

    /** Camera photos are cropped to the centre square covering this much of the short side. */
    public static final float CAMERA_CROP = 0.8f;

    private Digits() { }

    /**
     * Builds a grayscale copy of a picture, fed one ARGB row at a time, shrunk by a
     * whole-number factor (averaging k x k blocks) so its longer side is at most maxSide.
     * Keeps memory small on the phone: a 2592x1944 photo becomes ~324x243 bytes.
     */
    public static final class Shrinker {
        public final int w, h;
        public final byte[] gray;
        private final int k;
        private final int[] acc;
        private int rowsInBand, outY;

        public Shrinker(int srcW, int srcH, int maxSide) {
            int longSide = Math.max(srcW, srcH);
            k = Math.max(1, (longSide + maxSide - 1) / maxSide);
            w = Math.max(1, srcW / k);
            h = Math.max(1, srcH / k);
            gray = new byte[w * h];
            acc = new int[w];
        }

        /** Add the next source row (srcW ARGB pixels). */
        public void addRow(int[] argb) {
            if (outY >= h) return;
            int limit = Math.min(argb.length, w * k);
            for (int x = 0; x < limit; x++) {
                int p = argb[x];
                acc[x / k] += (((p >> 16) & 0xFF) * 77 + ((p >> 8) & 0xFF) * 150 + (p & 0xFF) * 29) >> 8;
            }
            if (++rowsInBand == k) {
                int div = k * k, base = outY * w;
                for (int x = 0; x < w; x++) {
                    gray[base + x] = (byte) (acc[x] / div);
                    acc[x] = 0;
                }
                rowsInBand = 0;
                outY++;
            }
        }
    }

    /** The centre square of a w x h picture covering frac of its shorter side: {x, y, side}. */
    public static int[] centerSquare(int w, int h, float frac) {
        int side = Math.max(1, (int) (Math.min(w, h) * frac));
        return new int[] {(w - side) / 2, (h - side) / 2, side};
    }

    /**
     * @param gray luminance, row-major, w*h bytes (read as unsigned); overwritten
     * @return 784 values in [0,1], or null if no digit was found
     */
    public static float[] toMnist(byte[] gray, int w, int h) {
        int n = w * h;

        // 1. Make the ink bright and the paper dark. Most pixels are paper, so compare
        //    how far pixels stray above vs below the median: the ink is the big stray side.
        int[] hist = new int[256];
        for (int i = 0; i < n; i++) {
            hist[gray[i] & 0xFF]++;
        }
        int median = 0;
        for (int c = 0, acc = 0; c < 256; c++) {
            acc += hist[c];
            if (acc * 2 >= n) {
                median = c;
                break;
            }
        }
        long above = 0, below = 0;
        for (int c = 0; c < 256; c++) {
            if (c > median) above += (long) (c - median) * hist[c];
            else below += (long) (median - c) * hist[c];
        }
        if (below > above) {
            for (int i = 0; i < n; i++) {
                gray[i] = (byte) (255 - (gray[i] & 0xFF));
            }
        }

        // 2. Even out the lighting: subtract a smooth estimate of the local paper level.
        flatten(gray, w, h);

        // 3. Threshold (Otsu), then keep the blobs that make up the digit.
        for (int c = 0; c < 256; c++) hist[c] = 0;
        int maxV = 0;
        for (int i = 0; i < n; i++) {
            int val = gray[i] & 0xFF;
            hist[val]++;
            if (val > maxV) maxV = val;
        }
        if (maxV < 30) {
            return null;                         // nothing stands out from the paper
        }
        // Never below the paper's noise: median + 8 x (median absolute deviation).
        int med = percentile(hist, n, 50);
        int[] dev = new int[256];
        for (int c = 0; c < 256; c++) dev[Math.abs(c - med)] += hist[c];
        int noise = med + 8 * Math.max(1, percentile(dev, n, 50));
        int t = Math.max(Math.max(otsu(hist, n), maxV / 4), Math.min(noise, maxV / 2));
        int[] labels = new int[n];
        int[] box = digitBox(gray, w, h, t, labels);   // {minX, minY, maxX, maxY, inkRef}
        if (box == null) {
            return null;
        }
        int minX = box[0], minY = box[1], maxX = box[2], maxY = box[3];
        float ref = Math.max(1, box[4]);

        // Copy the kept blobs into a crop (with room to thicken thin strokes).
        int bw0 = maxX - minX + 1, bh0 = maxY - minY + 1;
        int r = thickenRadius(labels, w, minX, minY, bw0, bh0);
        int bw = bw0 + 2 * r, bh = bh0 + 2 * r;
        float[] crop = new float[bw * bh];
        for (int y = 0; y < bh0; y++) {
            for (int x = 0; x < bw0; x++) {
                int i = (minY + y) * w + minX + x;
                if (labels[i] < 0) {             // negative label = kept blob
                    float f = (gray[i] & 0xFF) / ref;
                    crop[(y + r) * bw + x + r] = f > 1 ? 1 : f;
                }
            }
        }
        labels = null;
        if (r > 0) {
            dilate(crop, bw, bh, r);
        }

        // 4. Fit into 20x20, keeping aspect ratio.
        float scale = 20f / Math.max(bw, bh);
        int tw = Math.max(1, Math.min(20, (int) (bw * scale + 0.5f)));
        int th = Math.max(1, Math.min(20, (int) (bh * scale + 0.5f)));
        float[] small = resize(crop, bw, bh, tw, th);
        float top = 0;
        for (int i = 0; i < small.length; i++) {
            if (small[i] > top) top = small[i];
        }
        if (top > 0) {
            for (int i = 0; i < small.length; i++) small[i] /= top;
        }

        // 5. Centre of mass -> middle of the 28x28 field.
        float mass = 0, mx = 0, my = 0;
        for (int y = 0; y < th; y++) {
            for (int x = 0; x < tw; x++) {
                float p = small[y * tw + x];
                mass += p;
                mx += p * (x + 0.5f);
                my += p * (y + 0.5f);
            }
        }
        if (mass <= 0) {
            return null;
        }
        int ox = (int) Math.floor(14.5f - mx / mass);
        int oy = (int) Math.floor(14.5f - my / mass);
        float[] out = new float[784];
        for (int y = 0; y < th; y++) {
            int ty = y + oy;
            if (ty < 0 || ty >= 28) continue;
            for (int x = 0; x < tw; x++) {
                int tx = x + ox;
                if (tx < 0 || tx >= 28) continue;
                out[ty * 28 + tx] = small[y * tw + x];
            }
        }
        return out;
    }

    /**
     * Subtracts the local background level. The picture is cut into blocks; each block's
     * darkest value (taken over its 3x3 block neighbourhood, so a block inside a thick
     * stroke still sees paper) is the paper level there, interpolated smoothly between blocks.
     */
    static void flatten(byte[] v, int w, int h) {
        int b = Math.max(4, Math.max(w, h) / 12);
        int gw = (w + b - 1) / b, gh = (h + b - 1) / b;
        int[] blockMin = new int[gw * gh];
        for (int i = 0; i < blockMin.length; i++) blockMin[i] = 255;
        for (int y = 0; y < h; y++) {
            int row = (y / b) * gw;
            for (int x = 0; x < w; x++) {
                int val = v[y * w + x] & 0xFF;
                if (val < blockMin[row + x / b]) blockMin[row + x / b] = val;
            }
        }
        int[] bg = new int[gw * gh];
        for (int gy = 0; gy < gh; gy++) {
            for (int gx = 0; gx < gw; gx++) {
                int m = 255;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int yy = gy + dy, xx = gx + dx;
                        if (yy >= 0 && yy < gh && xx >= 0 && xx < gw && blockMin[yy * gw + xx] < m) {
                            m = blockMin[yy * gw + xx];
                        }
                    }
                }
                bg[gy * gw + gx] = m;
            }
        }
        for (int y = 0; y < h; y++) {
            float fy = (y + 0.5f) / b - 0.5f;
            int y0 = clamp((int) Math.floor(fy), 0, gh - 1), y1 = Math.min(y0 + 1, gh - 1);
            float ay = clampF(fy - y0);
            for (int x = 0; x < w; x++) {
                float fx = (x + 0.5f) / b - 0.5f;
                int x0 = clamp((int) Math.floor(fx), 0, gw - 1), x1 = Math.min(x0 + 1, gw - 1);
                float ax = clampF(fx - x0);
                float top = bg[y0 * gw + x0] * (1 - ax) + bg[y0 * gw + x1] * ax;
                float bot = bg[y1 * gw + x0] * (1 - ax) + bg[y1 * gw + x1] * ax;
                int val = (v[y * w + x] & 0xFF) - (int) (top * (1 - ay) + bot * ay);
                v[y * w + x] = (byte) (val < 0 ? 0 : val);
            }
        }
    }

    /**
     * Finds the connected blobs brighter than t (bridging gaps of a few pixels), keeps the ones that make up the digit
     * and returns their bounding box {minX, minY, maxX, maxY, inkRef}, or null.
     * Kept pixels are marked with a negative value in labels.
     *
     * Kept: the biggest blob, plus blobs at least 10% of its size lying near it.
     * Blobs touching the picture's edge (table, shadows) are ignored if any other blob exists.
     */
    static int[] digitBox(byte[] v, int w, int h, int t, int[] labels) {
        int n = w * h;
        int[] stack = new int[n];
        int count = 0;
        // Pixels this close count as touching, so a pen stroke with small breaks stays one blob.
        int gap = Math.max(1, Math.max(w, h) / 80);
        int cap = 64;
        int[] area = new int[cap], bx0 = new int[cap], by0 = new int[cap], bx1 = new int[cap], by1 = new int[cap];
        boolean[] edge = new boolean[cap];
        for (int start = 0; start < n; start++) {
            if (labels[start] != 0 || (v[start] & 0xFF) <= t) continue;
            if (count == cap) {
                cap *= 2;
                area = grow(area, cap); bx0 = grow(bx0, cap); by0 = grow(by0, cap);
                bx1 = grow(bx1, cap); by1 = grow(by1, cap);
                boolean[] e2 = new boolean[cap];
                System.arraycopy(edge, 0, e2, 0, count);
                edge = e2;
            }
            int id = count++;
            bx0[id] = w; by0[id] = h; bx1[id] = -1; by1[id] = -1;
            int sp = 0;
            stack[sp++] = start;
            labels[start] = id + 1;
            while (sp > 0) {
                int p = stack[--sp];
                int px = p % w, py = p / w;
                area[id]++;
                if (px < bx0[id]) bx0[id] = px;
                if (px > bx1[id]) bx1[id] = px;
                if (py < by0[id]) by0[id] = py;
                if (py > by1[id]) by1[id] = py;
                if (px == 0 || py == 0 || px == w - 1 || py == h - 1) edge[id] = true;
                for (int dy = -gap; dy <= gap; dy++) {
                    int yy = py + dy;
                    if (yy < 0 || yy >= h) continue;
                    for (int dx = -gap; dx <= gap; dx++) {
                        int xx = px + dx;
                        if (xx < 0 || xx >= w) continue;
                        int q = yy * w + xx;
                        if (labels[q] == 0 && (v[q] & 0xFF) > t) {
                            labels[q] = id + 1;
                            stack[sp++] = q;
                        }
                    }
                }
            }
        }
        stack = null;

        boolean anyInside = false;
        for (int i = 0; i < count; i++) {
            if (!edge[i]) anyInside = true;
        }
        int main = -1;
        for (int i = 0; i < count; i++) {
            if ((!anyInside || !edge[i]) && (main < 0 || area[i] > area[main])) main = i;
        }
        if (main < 0 || area[main] < 12) {
            return null;
        }
        int size = Math.max(bx1[main] - bx0[main], by1[main] - by0[main]) + 1;
        int reach = size / 2;
        boolean[] keep = new boolean[count];
        int minX = w, minY = h, maxX = -1, maxY = -1;
        for (int i = 0; i < count; i++) {
            boolean near = bx1[i] >= bx0[main] - reach && bx0[i] <= bx1[main] + reach
                    && by1[i] >= by0[main] - reach && by0[i] <= by1[main] + reach;
            if (i == main || ((!anyInside || !edge[i]) && near && area[i] * 10 >= area[main])) {
                keep[i] = true;
                if (bx0[i] < minX) minX = bx0[i];
                if (by0[i] < minY) minY = by0[i];
                if (bx1[i] > maxX) maxX = bx1[i];
                if (by1[i] > maxY) maxY = by1[i];
            }
        }

        // Mark kept pixels (negative) and find a robust "full ink" level: the 90th percentile.
        int[] inkHist = new int[256];
        int inkCount = 0;
        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                int i = y * w + x;
                int l = labels[i];
                if (l > 0 && keep[l - 1]) {
                    labels[i] = -1;
                    inkHist[v[i] & 0xFF]++;
                    inkCount++;
                }
            }
        }
        int ref = 255;
        for (int c = 255, acc = 0; c >= 0; c--) {
            acc += inkHist[c];
            if (acc * 10 >= inkCount) {
                ref = c;
                break;
            }
        }
        return new int[] {minX, minY, maxX, maxY, ref};
    }

    /**
     * Pen strokes are much thinner than MNIST's (~13% of the digit's size). Estimates the
     * stroke width as 2 * area / edge-pixels and returns how many pixels to thicken by.
     */
    static int thickenRadius(int[] labels, int w, int x0, int y0, int bw, int bh) {
        int area = 0, border = 0;
        for (int y = 0; y < bh; y++) {
            for (int x = 0; x < bw; x++) {
                int i = (y0 + y) * w + x0 + x;
                if (labels[i] >= 0) continue;
                area++;
                if (x == 0 || y == 0 || x == bw - 1 || y == bh - 1
                        || labels[i - 1] >= 0 || labels[i + 1] >= 0
                        || labels[i - w] >= 0 || labels[i + w] >= 0) {
                    border++;
                }
            }
        }
        if (border == 0) return 0;
        float width = 2f * area / border;
        float target = 0.12f * Math.max(bw, bh);
        if (width >= 0.75f * target) return 0;
        return (int) ((target - width) / 2 + 0.5f);
    }

    /** Grayscale dilation (max filter) with a (2r+1)x(2r+1) square, done row then column. */
    static void dilate(float[] img, int w, int h, int r) {
        float[] tmp = new float[img.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float m = 0;
                for (int k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) {
                    if (img[y * w + k] > m) m = img[y * w + k];
                }
                tmp[y * w + x] = m;
            }
        }
        for (int x = 0; x < w; x++) {
            for (int y = 0; y < h; y++) {
                float m = 0;
                for (int k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) {
                    if (tmp[k * w + x] > m) m = tmp[k * w + x];
                }
                img[y * w + x] = m;
            }
        }
    }

    private static int[] grow(int[] a, int cap) {
        int[] b = new int[cap];
        System.arraycopy(a, 0, b, 0, a.length);
        return b;
    }

    private static int clamp(int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    private static float clampF(float v) {
        return v < 0 ? 0 : (v > 1 ? 1 : v);
    }

    /** Smallest value c with at least pct% of the histogram's total at or below c. */
    static int percentile(int[] hist, int total, int pct) {
        long acc = 0;
        for (int c = 0; c < hist.length; c++) {
            acc += hist[c];
            if (acc * 100 >= (long) total * pct) return c;
        }
        return hist.length - 1;
    }

    /** Otsu's method: threshold that best splits the histogram into two classes. */
    static int otsu(int[] hist, int total) {
        double sumAll = 0;
        for (int i = 0; i < 256; i++) {
            sumAll += (double) i * hist[i];
        }
        double sumB = 0, bestVar = -1;
        int wB = 0, best = 127;
        for (int t = 0; t < 256; t++) {
            wB += hist[t];
            if (wB == 0) continue;
            int wF = total - wB;
            if (wF == 0) break;
            sumB += (double) t * hist[t];
            double mB = sumB / wB;
            double mF = (sumAll - sumB) / wF;
            double between = (double) wB * wF * (mB - mF) * (mB - mF);
            if (between > bestVar) {
                bestVar = between;
                best = t;
            }
        }
        return best;
    }

    /** Separable resize: area-average when shrinking, linear when enlarging. */
    static float[] resize(float[] src, int sw, int sh, int dw, int dh) {
        float[] tmp = new float[dw * sh];
        float[] line = new float[Math.max(sw, sh)];
        float[] res = new float[Math.max(dw, dh)];
        for (int y = 0; y < sh; y++) {
            System.arraycopy(src, y * sw, line, 0, sw);
            resample(line, sw, res, dw);
            System.arraycopy(res, 0, tmp, y * dw, dw);
        }
        float[] out = new float[dw * dh];
        for (int x = 0; x < dw; x++) {
            for (int y = 0; y < sh; y++) line[y] = tmp[y * dw + x];
            resample(line, sh, res, dh);
            for (int y = 0; y < dh; y++) out[y * dw + x] = res[y];
        }
        return out;
    }

    private static void resample(float[] src, int n, float[] dst, int m) {
        if (m < n) {
            float step = (float) n / m;           // source pixels per output pixel
            for (int i = 0; i < m; i++) {
                float a = i * step, b = a + step, sum = 0;
                for (int s = (int) a; s < n && s < b; s++) {
                    float lo = Math.max(a, s), hi = Math.min(b, s + 1);
                    sum += src[s] * (hi - lo);
                }
                dst[i] = sum / step;
            }
        } else {
            for (int i = 0; i < m; i++) {
                float pos = (i + 0.5f) * n / m - 0.5f;
                if (pos < 0) pos = 0;
                int s = (int) pos;
                if (s >= n - 1) {
                    dst[i] = src[n - 1];
                } else {
                    float f = pos - s;
                    dst[i] = src[s] * (1 - f) + src[s + 1] * f;
                }
            }
        }
    }
}
