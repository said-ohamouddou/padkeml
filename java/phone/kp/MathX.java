package kp;

/**
 * Math functions missing from CLDC 1.1 (no Math.exp / Math.log), accurate to ~1e-15
 * relative error so results match PyTorch's float32 closely.
 */
public final class MathX {

    private MathX() { }

    private static final double LN2 = 0.6931471805599453;

    /** e^x. */
    public static double exp(double x) {
        if (x > 709) return Double.POSITIVE_INFINITY;
        if (x < -745) return 0;
        int k = (int) Math.floor(x / LN2 + 0.5);
        double r = x - k * LN2;                // |r| <= ln2 / 2
        double term = 1, sum = 1;
        for (int n = 1; n < 18; n++) {
            term *= r / n;
            sum += term;
        }
        return sum * pow2(k);
    }

    /** Natural logarithm (x > 0). */
    public static double log(double x) {
        if (x <= 0) return x == 0 ? Double.NEGATIVE_INFINITY : Double.NaN;
        if (x == Double.POSITIVE_INFINITY) return x;
        long bits = Double.doubleToLongBits(x);
        int e = (int) ((bits >> 52) & 0x7FF);
        if (e == 0) {                          // subnormal: scale up first
            return log(x * 4503599627370496.0) - 52 * LN2;
        }
        int k = e - 1023;
        double m = Double.longBitsToDouble((bits & 0x000FFFFFFFFFFFFFL) | 0x3FF0000000000000L); // [1,2)
        if (m > 1.4142135623730951) {
            m *= 0.5;
            k++;
        }
        double s = (m - 1) / (m + 1);          // ln(m) = 2 atanh(s), |s| < 0.172
        double s2 = s * s, term = s, sum = 0;
        for (int n = 1; n < 40; n += 2) {
            sum += term / n;
            term *= s2;
        }
        return 2 * sum + k * LN2;
    }

    private static double pow2(int k) {
        double r = 1;
        double b = k < 0 ? 0.5 : 2;
        int n = k < 0 ? -k : k;
        while (n > 0) {
            if ((n & 1) != 0) r *= b;
            b *= b;
            n >>= 1;
        }
        return r;
    }

    public static float sigmoid(float x) {
        if (x >= 0) {
            return (float) (1 / (1 + exp(-x)));
        }
        double e = exp(x);
        return (float) (e / (1 + e));
    }

    public static float tanh(float x) {
        if (x > 20) return 1;
        if (x < -20) return -1;
        double e = exp(2.0 * x);
        return (float) ((e - 1) / (e + 1));
    }

    /**
     * Error function, |error| < 2e-12:
     * erf(x) = 2/sqrt(pi) * e^(-x^2) * sum_n (2x^2)^n x / (1*3*...*(2n+1)), all terms positive.
     */
    public static double erf(double x) {
        double ax = Math.abs(x);
        if (ax >= 5) return x < 0 ? -1 : 1;
        double t2 = 2 * ax * ax, term = ax, sum = ax;
        for (int n = 0; term > sum * 1e-17; n++) {
            term *= t2 / (2 * n + 3);
            sum += term;
        }
        double r = 1.1283791670955126 * exp(-ax * ax) * sum;
        return x < 0 ? -r : r;
    }
}
