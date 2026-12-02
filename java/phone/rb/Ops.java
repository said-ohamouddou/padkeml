package rb;

/** The operations, on flat C,H,W float arrays. Parameter layouts match retrobench/convert.py. */
final class Ops {

    private Ops() { }

    // Activation codes (shared with Python).
    static final int NONE = 0, RELU = 1, CLAMP = 2, LEAKY = 3, SIGMOID = 4, TANH = 5,
            HARDSIGMOID = 6, HARDSWISH = 7, SILU = 8, GELU = 9, GELU_TANH = 10, ELU = 11;

    /**
     * 2D convolution. p = {inC, inH, inW, outC, outH, outW, kh, kw, sh, sw, ph, pw, dh, dw, groups, act}.
     * Weights are [outC][inC/groups][kh][kw]; bias may be empty.
     */
    static void conv(float[] in, float[] out, float[] w, float[] b, int[] p) {
        int inC = p[0], h = p[1], wd = p[2], outC = p[3], oh = p[4], ow = p[5];
        int kh = p[6], kw = p[7], sh = p[8], sw = p[9], ph = p[10], pw = p[11], dh = p[12], dw = p[13];
        int groups = p[14];
        int plane = h * wd, oplane = oh * ow, kk = kh * kw;
        int icg = inC / groups, ocg = outC / groups;
        boolean hasBias = b.length > 0;

        if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 && groups == 1) {
            // Pointwise (1x1) convolution: a matrix product, done channel by channel.
            for (int oc = 0; oc < outC; oc++) {
                int ob = oc * plane;
                float bias = hasBias ? b[oc] : 0f;
                for (int i = 0; i < plane; i++) out[ob + i] = bias;
                int wb = oc * inC;
                for (int ic = 0; ic < inC; ic++) {
                    float wv = w[wb + ic];
                    int ib = ic * plane;
                    for (int i = 0; i < plane; i++) out[ob + i] += wv * in[ib + i];
                }
            }
            return;
        }

        // Weight by weight ("weight-stationary"): each weight is loaded once and applied along output rows.
        // Every output still adds bias, then its terms in (ic, ky, kx) order, skipping padding, so the
        // float results are the same as summing per output.
        for (int oc = 0; oc < outC; oc++) {
            int icStart = (oc / ocg) * icg;
            int wOc = oc * icg * kk;
            float bias = hasBias ? b[oc] : 0f;
            int ob = oc * oplane;
            for (int i = 0; i < oplane; i++) out[ob + i] = bias;
            for (int ic = 0; ic < icg; ic++) {
                int ib = (icStart + ic) * plane;
                int wb = wOc + ic * kk;
                for (int ky = 0; ky < kh; ky++) {
                    int offY = ky * dh - ph;                      // input row = oy * sh + offY
                    int lastY = h - 1 - offY;
                    if (lastY < 0) continue;
                    int oy0 = offY >= 0 ? 0 : (-offY + sh - 1) / sh;
                    int oy1 = Math.min(oh - 1, lastY / sh);
                    for (int kx = 0; kx < kw; kx++) {
                        int offX = kx * dw - pw;                  // input column = ox * sw + offX
                        int lastX = wd - 1 - offX;
                        if (lastX < 0) continue;
                        int ox0 = offX >= 0 ? 0 : (-offX + sw - 1) / sw;
                        int ox1 = Math.min(ow - 1, lastX / sw);
                        if (ox0 > ox1) continue;
                        float wv = w[wb + ky * kw + kx];
                        for (int oy = oy0; oy <= oy1; oy++) {
                            int o = ob + oy * ow + ox0;
                            int end = o + (ox1 - ox0);
                            int ii = ib + (oy * sh + offY) * wd + ox0 * sw + offX;
                            if (sw == 1) {
                                for (; o <= end; o++, ii++) out[o] += wv * in[ii];
                            } else {
                                for (; o <= end; o++, ii += sw) out[o] += wv * in[ii];
                            }
                        }
                    }
                }
            }
        }
    }

    /** Fully connected: w is [outF][inF]. */
    static void linear(float[] in, float[] out, float[] w, float[] b, int inF, int outF) {
        boolean hasBias = b.length > 0;
        for (int o = 0; o < outF; o++) {
            float s = hasBias ? b[o] : 0f;
            int wb = o * inF;
            for (int i = 0; i < inF; i++) s += w[wb + i] * in[i];
            out[o] = s;
        }
    }

    /** Per-channel scale and shift (a BatchNorm that could not be merged into a conv). */
    static void affine(float[] in, float[] out, float[] scale, float[] shift, int c, int hw) {
        for (int ch = 0; ch < c; ch++) {
            float s = scale[ch], t = shift[ch];
            int base = ch * hw;
            for (int i = 0; i < hw; i++) out[base + i] = in[base + i] * s + t;
        }
    }

    /** Applies an activation in place to o[0..n). */
    static void act(float[] o, int n, int type, float a, float b) {
        switch (type) {
            case NONE:
                return;
            case RELU:
                for (int i = 0; i < n; i++) if (o[i] < 0f) o[i] = 0f;
                return;
            case CLAMP:
                for (int i = 0; i < n; i++) {
                    float v = o[i];
                    o[i] = v < a ? a : (v > b ? b : v);
                }
                return;
            case LEAKY:
                for (int i = 0; i < n; i++) if (o[i] < 0f) o[i] *= a;
                return;
            case SIGMOID:
                for (int i = 0; i < n; i++) o[i] = MathX.sigmoid(o[i]);
                return;
            case TANH:
                for (int i = 0; i < n; i++) o[i] = MathX.tanh(o[i]);
                return;
            case HARDSIGMOID:
                for (int i = 0; i < n; i++) o[i] = relu6(o[i] + 3f) / 6f;
                return;
            case HARDSWISH:
                for (int i = 0; i < n; i++) o[i] = o[i] * relu6(o[i] + 3f) / 6f;
                return;
            case SILU:
                for (int i = 0; i < n; i++) o[i] = o[i] * MathX.sigmoid(o[i]);
                return;
            case GELU:
                for (int i = 0; i < n; i++) {
                    double v = o[i];
                    o[i] = (float) (0.5 * v * (1 + MathX.erf(v * 0.7071067811865476)));
                }
                return;
            case GELU_TANH:
                for (int i = 0; i < n; i++) {
                    float v = o[i];
                    o[i] = 0.5f * v * (1f + MathX.tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                }
                return;
            case ELU:
                for (int i = 0; i < n; i++) {
                    if (o[i] < 0f) o[i] = (float) (a * (MathX.exp(o[i]) - 1));
                }
                return;
            default:
                throw new IllegalStateException("unknown activation " + type);
        }
    }

    private static float relu6(float v) {
        return v < 0f ? 0f : (v > 6f ? 6f : v);
    }

    /** p = {C, inH, inW, outH, outW, kh, kw, sh, sw, ph, pw, dh, dw}. Padding counts as -infinity. */
    static void maxPool(float[] in, float[] out, int[] p) {
        int c = p[0], h = p[1], wd = p[2], oh = p[3], ow = p[4], kh = p[5], kw = p[6];
        int sh = p[7], sw = p[8], ph = p[9], pw = p[10], dh = p[11], dw = p[12];
        int k = 0;
        for (int ch = 0; ch < c; ch++) {
            int base = ch * h * wd;
            for (int oy = 0; oy < oh; oy++) {
                for (int ox = 0; ox < ow; ox++) {
                    float m = Float.NEGATIVE_INFINITY;
                    for (int ky = 0; ky < kh; ky++) {
                        int iy = oy * sh - ph + ky * dh;
                        if (iy < 0 || iy >= h) continue;
                        for (int kx = 0; kx < kw; kx++) {
                            int ix = ox * sw - pw + kx * dw;
                            if (ix < 0 || ix >= wd) continue;
                            float v = in[base + iy * wd + ix];
                            if (v > m || v != v) m = v;      // NaN propagates, like PyTorch
                        }
                    }
                    out[k++] = m;
                }
            }
        }
    }

    /**
     * p = {C, inH, inW, outH, outW, kh, kw, sh, sw, ph, pw, countIncludePad, divisorOverride}.
     * Same window and divisor rules as PyTorch's avg_pool2d (incl. ceil_mode windows).
     */
    static void avgPool(float[] in, float[] out, int[] p) {
        int c = p[0], h = p[1], wd = p[2], oh = p[3], ow = p[4], kh = p[5], kw = p[6];
        int sh = p[7], sw = p[8], ph = p[9], pw = p[10];
        boolean includePad = p[11] != 0;
        int divisor = p[12];
        int k = 0;
        for (int ch = 0; ch < c; ch++) {
            int base = ch * h * wd;
            for (int oy = 0; oy < oh; oy++) {
                for (int ox = 0; ox < ow; ox++) {
                    int hs = oy * sh - ph, ws = ox * sw - pw;
                    int he = Math.min(hs + kh, h + ph), we = Math.min(ws + kw, wd + pw);
                    int poolSize = (he - hs) * (we - ws);
                    hs = Math.max(hs, 0);
                    ws = Math.max(ws, 0);
                    he = Math.min(he, h);
                    we = Math.min(we, wd);
                    if (hs >= he || ws >= we) {
                        out[k++] = 0f;
                        continue;
                    }
                    float s = 0f;
                    for (int y = hs; y < he; y++) {
                        for (int x = ws; x < we; x++) s += in[base + y * wd + x];
                    }
                    int div = divisor != 0 ? divisor : (includePad ? poolSize : (he - hs) * (we - ws));
                    out[k++] = s / div;
                }
            }
        }
    }

    /** Adaptive average / max pooling. p = {C, inH, inW, outH, outW}. */
    static void adaptive(float[] in, float[] out, int[] p, boolean max) {
        int c = p[0], h = p[1], wd = p[2], oh = p[3], ow = p[4];
        int k = 0;
        for (int ch = 0; ch < c; ch++) {
            int base = ch * h * wd;
            for (int oy = 0; oy < oh; oy++) {
                int ys = oy * h / oh, ye = ((oy + 1) * h + oh - 1) / oh;
                for (int ox = 0; ox < ow; ox++) {
                    int xs = ox * wd / ow, xe = ((ox + 1) * wd + ow - 1) / ow;
                    if (max) {
                        float m = Float.NEGATIVE_INFINITY;
                        for (int y = ys; y < ye; y++) {
                            for (int x = xs; x < xe; x++) {
                                float v = in[base + y * wd + x];
                                if (v > m || v != v) m = v;
                            }
                        }
                        out[k++] = m;
                    } else {
                        float s = 0f;
                        for (int y = ys; y < ye; y++) {
                            for (int x = xs; x < xe; x++) s += in[base + y * wd + x];
                        }
                        out[k++] = s / ((ye - ys) * (xe - xs));
                    }
                }
            }
        }
    }

    /**
     * Element-wise add or multiply. p = {size, mode, C, HW, act}.
     * mode 0: same shape. mode 1: b has one value per channel (broadcast over H,W).
     */
    static void binary(float[] a, float[] b, float[] o, int[] p, boolean mul) {
        int n = p[0];
        if (p[1] == 0) {
            if (mul) for (int i = 0; i < n; i++) o[i] = a[i] * b[i];
            else for (int i = 0; i < n; i++) o[i] = a[i] + b[i];
        } else {
            int c = p[2], hw = p[3];
            for (int ch = 0; ch < c; ch++) {
                float v = b[ch];
                int base = ch * hw;
                if (mul) for (int i = 0; i < hw; i++) o[base + i] = a[base + i] * v;
                else for (int i = 0; i < hw; i++) o[base + i] = a[base + i] + v;
            }
        }
    }

    /** Softmax (or log-softmax) over the whole vector. */
    static void softmax(float[] a, float[] o, int n, boolean log) {
        float max = a[0];
        for (int i = 1; i < n; i++) if (a[i] > max) max = a[i];
        double sum = 0;
        for (int i = 0; i < n; i++) sum += MathX.exp(a[i] - max);
        if (log) {
            float ls = (float) MathX.log(sum);
            for (int i = 0; i < n; i++) o[i] = a[i] - max - ls;
        } else {
            for (int i = 0; i < n; i++) o[i] = (float) (MathX.exp(a[i] - max) / sum);
        }
    }
}
