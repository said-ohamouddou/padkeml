package kp;

import javax.microedition.lcdui.*;

/**
 * The "Try it" answer: what the model saw, its answer in big type, how sure it is, and a bar per
 * class (TinySCAN's result page). Up to 10 classes with short names (digits) get a bar each, in
 * class order; other models get their five most likely classes as labelled rows.
 */
final class AnswerCanvas extends Canvas {

    private static final int BG = 0x101820;
    private static final int TEXT = 0xFFFFFF;
    private static final int DIM = 0x8899AA;
    private static final int ACCENT = 0xFFCC00;
    private static final int BAR = 0x3A6EA5;
    private static final int ROWS = 5;

    private final String title;
    private final int[] argb;
    private final int pw, ph;
    private final String[] names;
    private final float[] probs;
    private final int best;
    private final String timing;
    private final boolean columns;
    private String footer;

    /**
     * argb: the picture the model saw (pw x ph); names and probs: every class, in class order;
     * timing: one line of times; footer: one more line (e.g. where the try was saved).
     */
    AnswerCanvas(String title, int[] argb, int pw, int ph, String[] names, float[] probs, String timing,
                 String footer) {
        this.title = title;
        this.argb = argb;
        this.pw = pw;
        this.ph = ph;
        this.names = names;
        this.probs = probs;
        this.timing = timing;
        this.footer = footer;
        int b = 0;
        for (int i = 1; i < probs.length; i++) if (probs[i] > probs[b]) b = i;
        best = b;
        boolean shortNames = probs.length <= 10;
        for (int i = 0; i < names.length && shortNames; i++) if (names[i].length() > 2) shortNames = false;
        columns = shortNames;
    }

    void setFooter(String text) {
        footer = text;
        repaint();
    }

    protected void paint(Graphics g) {
        int w = getWidth(), h = getHeight();
        int m = 6;
        Font small = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_PLAIN, Font.SIZE_SMALL);
        Font bold = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_BOLD, Font.SIZE_MEDIUM);
        int line = small.getHeight();

        g.setColor(BG);
        g.fillRect(0, 0, w, h);

        g.setFont(small);
        g.setColor(DIM);
        g.drawString(fit(title, small, w - 2 * m), m, m, Graphics.LEFT | Graphics.TOP);
        int top = m + line + 4;

        // Footer at the very bottom.
        int footerH = 0;
        if (footer != null && footer.length() > 0) {
            footerH = line + 2;
            g.drawString(fit(footer, small, w - 2 * m), w / 2, h - m, Graphics.HCENTER | Graphics.BOTTOM);
        }

        // The bars take the lower part of the screen, above the footer.
        int barsBottom, barsTop;
        if (columns) {
            barsBottom = h - m - footerH - line;
            int barsMax = Math.max(20, h * 3 / 10 - line);
            barsTop = barsBottom - barsMax;
        } else {
            int n = Math.min(ROWS, probs.length);
            barsBottom = h - m - footerH;
            barsTop = barsBottom - n * (line + 2);
        }

        // Upper area: the picture (left) and the answer (right).
        int infoH = line + 4;
        int areaH = Math.max(28, barsTop - top - infoH - 6);
        int zoom = Math.max(1, Math.min((w / 2 - m) / pw, areaH / ph));
        int bw = pw * zoom, bh = ph * zoom;
        int imgY = top + Math.max(0, (areaH - bh) / 2);
        for (int y = 0; y < ph; y++) {
            for (int x = 0; x < pw; x++) {
                g.setColor(argb[y * pw + x] & 0xFFFFFF);
                g.fillRect(m + x * zoom, imgY + y * zoom, zoom, zoom);
            }
        }
        g.setColor(DIM);
        g.drawRect(m - 1, imgY - 1, bw + 1, bh + 1);

        int rightX = m + bw + m;
        int rightW = Math.max(10, w - rightX - m);
        int cx = rightX + rightW / 2;
        int boxH = Math.max(bh, 3 * line);
        g.setFont(small);
        g.setColor(DIM);
        g.drawString("It's", cx, imgY, Graphics.HCENTER | Graphics.TOP);
        drawBig(g, names[best], cx, imgY + line, rightW, boxH - 2 * line - 4);
        g.setFont(bold);
        g.setColor(ACCENT);
        g.drawString(percent(probs[best]) + " sure", cx, imgY + boxH, Graphics.HCENTER | Graphics.BOTTOM);

        g.setFont(small);
        g.setColor(DIM);
        g.drawString(fit(timing, small, w - 2 * m), w / 2, barsTop - 4, Graphics.HCENTER | Graphics.BOTTOM);

        if (columns) {
            int n = probs.length;
            int slot = (w - 2 * m) / n;
            int barsMax = barsBottom - barsTop;
            for (int i = 0; i < n; i++) {
                int bx = m + i * slot;
                int len = Math.max(1, (int) (probs[i] * barsMax));
                g.setColor(i == best ? ACCENT : BAR);
                g.fillRect(bx + 2, barsBottom - len, slot - 4, len);
                g.setColor(i == best ? ACCENT : TEXT);
                g.drawString(names[i], bx + slot / 2, barsBottom + 1, Graphics.HCENTER | Graphics.TOP);
            }
        } else {
            boolean[] used = new boolean[probs.length];
            int nameW = (w - 2 * m) * 2 / 5, pctW = small.stringWidth("100%") + 4;
            int barX = m + nameW, barMax = Math.max(4, w - m - pctW - barX);
            for (int r = 0; r < Math.min(ROWS, probs.length); r++) {
                int k = -1;
                for (int i = 0; i < probs.length; i++) if (!used[i] && (k < 0 || probs[i] > probs[k])) k = i;
                used[k] = true;
                int y = barsTop + r * (line + 2);
                g.setColor(k == best ? ACCENT : TEXT);
                g.drawString(fit(names[k], small, nameW - 4), m, y, Graphics.LEFT | Graphics.TOP);
                g.setColor(k == best ? ACCENT : BAR);
                g.fillRect(barX, y + 2, Math.max(1, (int) (probs[k] * barMax)), line - 4);
                g.setColor(k == best ? ACCENT : TEXT);
                g.drawString(percent(probs[k]), w - m, y, Graphics.RIGHT | Graphics.TOP);
            }
        }
    }

    /** Draws text as large as fits in (maxW x maxH) by scaling up the font's pixels. */
    private static void drawBig(Graphics g, String s, int cx, int y, int maxW, int maxH) {
        Font f = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_BOLD, Font.SIZE_LARGE);
        int tw = Math.max(1, f.stringWidth(s)), th = f.getHeight();
        if (tw > maxW) {                        // too long to scale up: plain large text
            g.setFont(f);
            g.setColor(TEXT);
            g.drawString(s, cx, y + Math.max(0, (maxH - th) / 2), Graphics.HCENTER | Graphics.TOP);
            return;
        }
        Image tmp = Image.createImage(tw, th);
        Graphics tg = tmp.getGraphics();
        tg.setColor(0xFFFFFF);
        tg.fillRect(0, 0, tw, th);
        tg.setColor(0x000000);
        tg.setFont(f);
        tg.drawString(s, 0, 0, Graphics.LEFT | Graphics.TOP);
        int[] px = new int[tw * th];
        tmp.getRGB(px, 0, tw, 0, 0, tw, th);

        // Trim empty rows above and below the text so it can be drawn bigger.
        int first = th, last = -1;
        for (int r = 0; r < th; r++) {
            for (int c = 0; c < tw; c++) {
                if ((px[r * tw + c] & 0xFF) < 128) {
                    if (r < first) first = r;
                    last = r;
                }
            }
        }
        if (last < 0) return;
        int gh = last - first + 1;
        int z = Math.max(1, Math.min(maxW / tw, maxH / gh));
        int x0 = cx - tw * z / 2;
        int y0 = y + Math.max(0, (maxH - gh * z) / 2);
        g.setColor(TEXT);
        for (int r = first; r <= last; r++) {
            for (int c = 0; c < tw; c++) {
                if ((px[r * tw + c] & 0xFF) < 128) g.fillRect(x0 + c * z, y0 + (r - first) * z, z, z);
            }
        }
    }

    private static String percent(float p) {
        return (int) (p * 100 + 0.5f) + "%";
    }

    private static String fit(String s, Font f, int width) {
        if (f.stringWidth(s) <= width) return s;
        while (s.length() > 1 && f.stringWidth(s + "...") > width) s = s.substring(0, s.length() - 1);
        return s + "...";
    }
}
