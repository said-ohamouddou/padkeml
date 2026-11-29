package rb;

import javax.microedition.lcdui.*;

/**
 * The results page: the main numbers at the top, then a grid of the test inputs, each with the
 * model's answer (green: right, red: wrong with the true class in brackets, white: no label).
 * Left/right (or 4/6, up/down) show the next or previous inputs. Inputs that are not images
 * (e.g. feature vectors) are listed as text instead. A benchmark with a single input (useful for
 * big images, which leave no memory for more) shows it large, with its five best classes.
 */
final class ResultsCanvas extends Canvas implements CommandListener {

    private static final int BG = 0x101820;
    private static final int TEXT = 0xFFFFFF;
    private static final int DIM = 0x8899AA;
    private static final int GOOD = 0x33CC66;
    private static final int BAD = 0xFF5555;
    private static final int GAP = 4;

    private final Display display;
    private final Displayable back;
    private final Bench bench;
    private final String[] classNames;      // may be null: class numbers are shown instead
    private final Command backCommand = new Command("Back", Command.BACK, 1);

    private final boolean images;
    private final int c, h, w;
    private int page;
    private int pages = 1;
    private Image[] cache;
    private int cachePage = -1, cacheSide;

    ResultsCanvas(Display display, Displayable back, Bench bench, String[] classNames) {
        this.display = display;
        this.back = back;
        this.bench = bench;
        this.classNames = classNames;
        int[] s = bench.inputShape;
        images = s != null && s.length == 3 && s[1] >= 4 && s[2] >= 4 && bench.data != null;
        c = images ? s[0] : 0;
        h = images ? s[1] : 0;
        w = images ? s[2] : 0;
        addCommand(backCommand);
        setCommandListener(this);
    }

    void show() {
        display.setCurrent(this);
    }

    public void commandAction(Command cmd, Displayable d) {
        if (cmd == backCommand) {
            cache = null;            // free the thumbnails
            display.setCurrent(back);
        }
    }

    protected void keyPressed(int key) {
        int a = 0;
        try {
            a = getGameAction(key);
        } catch (IllegalArgumentException e) {
            // not a game key
        }
        if (a == RIGHT || a == DOWN || key == KEY_NUM6 || key == KEY_NUM8) turn(1);
        else if (a == LEFT || a == UP || key == KEY_NUM4 || key == KEY_NUM2) turn(-1);
    }

    protected void keyRepeated(int key) {
        keyPressed(key);
    }

    private void turn(int by) {
        int p = page + by;
        if (p < 0 || p >= pages) return;
        page = p;
        repaint();
    }

    protected void paint(Graphics g) {
        int sw = getWidth(), sh = getHeight();
        Font small = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_PLAIN, Font.SIZE_SMALL);
        Font bold = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_BOLD, Font.SIZE_SMALL);
        int lh = small.getHeight();
        g.setColor(BG);
        g.fillRect(0, 0, sw, sh);

        // ---- the numbers ----
        int y = 2;
        String[] lines = {
            bench.labelled > 0 ? "Top-1 " + Bench.percent(bench.correct, bench.labelled) + " (" + bench.correct
                    + "/" + bench.labelled + ")" : "No labels",
            "Input " + bench.shapeText() + ", batch " + Bench.BATCH + ", " + bench.n + " x " + bench.runs + " runs",
            "Median " + bench.medianMs + " ms, first " + bench.firstRun + " ms",
            parity(),
            memory(),
        };
        int headerH = bold.getHeight();
        if (bench.n == 1) {
            pages = 1;
            page = 0;
            paintSingle(g, sw, sh, small, bold, lines);
            return;
        }
        // Short screens show the numbers on the first page only, to leave room for the inputs.
        boolean numbersEveryPage = sh >= 240;
        int topWith = y + headerH + 1 + lines.length * lh + 3;
        int topWithout = y + headerH + 3;

        // ---- grid geometry (needed for the page count in the header) ----
        int n = bench.n;
        int[] first0 = layout(sw, sh - topWith, lh);
        int[] later = numbersEveryPage ? first0 : layout(sw, sh - topWithout, lh);
        int cap0 = first0[0] * first0[1], capN = later[0] * later[1];
        pages = n <= cap0 ? 1 : 1 + (n - cap0 + capN - 1) / capN;
        if (page >= pages) page = pages - 1;
        boolean numbers = page == 0 || numbersEveryPage;
        int[] lay = page == 0 ? first0 : later;
        int cols = lay[0], side = lay[2], cellH = lay[3];
        int top = numbers ? topWith : topWithout;
        int first = page == 0 ? 0 : cap0 + (page - 1) * capN;
        int count = Math.min(cols * lay[1], n - first);

        // header: name, page number and arrows
        g.setFont(bold);
        g.setColor(TEXT);
        String pageText = (page + 1) + "/" + pages;
        int arrows = pages > 1 ? 2 * (lh / 2) + 6 : 0;
        int nameW = sw - 4 - bold.stringWidth(pageText) - arrows - 6;
        g.drawString(fit(bench.name, bold, nameW), 2, y, Graphics.LEFT | Graphics.TOP);
        int px = sw - 2 - (pages > 1 ? lh / 2 + 2 : 0);
        g.drawString(pageText, px, y, Graphics.RIGHT | Graphics.TOP);
        if (pages > 1) {
            int t = lh / 2, cy = y + headerH / 2;
            int lx = px - bold.stringWidth(pageText) - 3;
            g.setColor(page > 0 ? TEXT : DIM);
            g.fillTriangle(lx, cy - t / 2 - 1, lx, cy + t / 2 + 1, lx - t, cy);
            int rx = sw - 2 - t;
            g.setColor(page < pages - 1 ? TEXT : DIM);
            g.fillTriangle(rx, cy - t / 2 - 1, rx, cy + t / 2 + 1, rx + t, cy);
        }
        y += headerH + 1;
        g.setFont(small);
        g.setColor(DIM);
        for (int k = 0; numbers && k < lines.length; k++) {
            g.drawString(fit(lines[k], small, sw - 4), 2, y, Graphics.LEFT | Graphics.TOP);
            y += lh;
        }
        g.drawLine(0, top - 2, sw, top - 2);

        // ---- the inputs ----
        if (images) {
            Image[] thumbs = thumbs(first, count, side);
            int left = (sw - cols * side - (cols - 1) * GAP) / 2;
            for (int k = 0; k < count; k++) {
                int i = first + k;
                int x0 = left + (k % cols) * (side + GAP);
                int y0 = top + (k / cols) * cellH;
                if (thumbs[k] != null) {
                    g.drawImage(thumbs[k], x0 + side / 2, y0 + side / 2, Graphics.HCENTER | Graphics.VCENTER);
                }
                int col = colour(i);
                if (col == BAD) {
                    g.setColor(BAD);
                    g.drawRect(x0 - 1, y0 - 1, side + 1, side + 1);
                }
                g.setColor(col);
                g.drawString(answer(i, small, side + GAP), x0 + side / 2, y0 + side + 1,
                        Graphics.HCENTER | Graphics.TOP);
            }
        } else {
            for (int k = 0; k < count; k++) {
                int i = first + k;
                g.setColor(colour(i));
                g.drawString(fit("#" + i + "  " + answer(i, small, sw), small, sw - 4), 2, top + k * lh,
                        Graphics.LEFT | Graphics.TOP);
            }
        }
    }

    /** One input: the numbers, the picture as large as fits, the answer and the five best classes. */
    private void paintSingle(Graphics g, int sw, int sh, Font small, Font bold, String[] lines) {
        int lh = small.getHeight();
        int y = 2;
        g.setFont(bold);
        g.setColor(TEXT);
        g.drawString(fit(bench.name, bold, sw - 4), 2, y, Graphics.LEFT | Graphics.TOP);
        y += bold.getHeight() + 1;
        g.setFont(small);
        g.setColor(DIM);
        for (int k = 0; k < lines.length; k++) {
            g.drawString(fit(lines[k], small, sw - 4), 2, y, Graphics.LEFT | Graphics.TOP);
            y += lh;
        }
        g.drawLine(0, y + 1, sw, y + 1);
        y += 4;

        int[] cls = bench.topClass[0];
        float[] prob = bench.topProb[0];
        int label = bench.labels[0];
        boolean wrong = label >= 0 && label != bench.pred[0];
        int textRows = 1 + (wrong ? 1 : 0) + cls.length;
        int textW = sw;                       // width left for the answer and the class list
        int side = Math.min(sw - 2 * GAP, sh - y - textRows * lh - GAP);
        if (images && side >= 48) {          // the picture above the answer
            drawPicture(g, sw / 2, y, side, wrong);
            y += side + GAP;
        } else if (images) {                 // short screen: the picture beside the answer
            side = Math.min((sw - 3 * GAP) / 2, Math.min(textRows * lh, sh - y - GAP));
            if (side >= 24) {
                drawPicture(g, sw - GAP - side / 2, y, side, wrong);
                textW = sw - side - 2 * GAP;
            }
        }

        g.setFont(bold);
        g.setColor(colour(0));
        g.drawString(fit("Predicted: " + name(bench.pred[0]), bold, textW - 4), 2, y, Graphics.LEFT | Graphics.TOP);
        y += lh;
        if (wrong) {
            g.setFont(small);
            g.drawString(fit("True: " + name(label), small, textW - 4), 2, y, Graphics.LEFT | Graphics.TOP);
            y += lh;
        }

        // the best classes: name, bar, percent
        g.setFont(small);
        int pctW = small.stringWidth("100%") + 2;
        int nameW = Math.min(textW / 3, small.stringWidth("automobile") + 2);
        int barX = 2 + nameW + 2, barW = Math.max(4, textW - barX - pctW - 4);
        for (int t = 0; t < cls.length && y + lh <= sh; t++) {
            boolean isPred = t == 0;
            g.setColor(isPred ? colour(0) : DIM);
            g.drawString(fit(name(cls[t]), small, nameW), 2, y, Graphics.LEFT | Graphics.TOP);
            int bw = (int) (prob[t] * barW + 0.5f);
            g.setColor(isPred ? colour(0) : 0x3A6EA5);
            g.fillRect(barX, y + lh / 4, Math.max(1, bw), lh / 2);
            g.setColor(isPred ? TEXT : DIM);
            g.drawString((int) (prob[t] * 100 + 0.5f) + "%", textW - 2, y, Graphics.RIGHT | Graphics.TOP);
            y += lh;
        }
    }

    /** The single input's picture, centred on cx, top at y, in a side x side box. */
    private void drawPicture(Graphics g, int cx, int y, int side, boolean wrong) {
        Image pic = thumbs(0, 1, side)[0];
        if (pic == null) return;
        int pw = pic.getWidth(), ph = pic.getHeight();
        g.drawImage(pic, cx, y + side / 2, Graphics.HCENTER | Graphics.VCENTER);
        if (wrong) {
            g.setColor(BAD);
            g.drawRect(cx - pw / 2 - 1, y + side / 2 - ph / 2 - 1, pw + 1, ph + 1);
        }
    }

    /**
     * {columns, rows, picture side, cell height} for a grid in the given height. Pictures are
     * made a little smaller when that fits one more row.
     */
    private int[] layout(int sw, int avail, int lh) {
        if (!images) return new int[] {1, Math.max(1, avail / lh), 0, lh};
        int cols = sw >= 160 ? 4 : 3;
        int side = (sw - (cols + 1) * GAP) / cols;
        int big = Math.max(h, w);
        if (side >= 2 * big) side = side / big * big;    // whole multiples look sharper when they fit
        int rows = avail / (side + lh + GAP);
        int smaller = avail / (rows + 1) - lh - GAP;
        if (rows == 0 || smaller >= side * 3 / 4) {
            side = Math.max(8, Math.min(side, smaller));
            rows++;
        }
        return new int[] {cols, rows, side, side + lh + GAP};
    }

    /** Thumbnails for one page, made once per page (and dropped when the page changes). */
    private Image[] thumbs(int first, int count, int side) {
        if (cache != null && cachePage == page && cacheSide == side) return cache;
        cache = null;                                   // let the old page's images go first
        Image[] out = new Image[count];
        int tw = side, th = side;
        if (h > w) tw = Math.max(1, w * side / h);
        else if (w > h) th = Math.max(1, h * side / w);
        int[] argb = new int[tw * th];
        for (int k = 0; k < count; k++) {
            try {
                bench.data.thumbnail(first + k, c, h, w, tw, th, argb);
                out[k] = Image.createRGBImage(argb, tw, th, false);
            } catch (OutOfMemoryError e) {
                out[k] = null;                          // draw the answer without its picture
            }
        }
        cache = out;
        cachePage = page;
        cacheSide = side;
        return out;
    }

    private int colour(int i) {
        int label = bench.labels[i];
        if (label < 0) return TEXT;
        return bench.pred[i] == label ? GOOD : BAD;
    }

    /** "7", or "8 (9)" when wrong and it fits. */
    private String answer(int i, Font f, int width) {
        String p = name(bench.pred[i]);
        int label = bench.labels[i];
        if (label >= 0 && label != bench.pred[i]) {
            String both = p + " (" + name(label) + ")";
            if (f.stringWidth(both) <= width) return both;
        }
        return fit(p, f, width);
    }

    private String name(int k) {
        if (classNames != null && k >= 0 && k < classNames.length) return classNames[k];
        return String.valueOf(k);
    }

    private String parity() {
        if (bench.refAgree < 0) return "No PC reference in the jar";
        if (bench.refMaxRel == bench.refMaxRel) {
            return "Parity " + (bench.refMaxRel <= 1e-3f ? "OK" : "CHECK") + ", max diff " + sci(bench.refMaxRel);
        }
        return "Same top-1 as PC " + bench.refAgree + "/" + bench.n;
    }

    private String memory() {
        if (bench.memoryMeasured()) {
            return "Heap " + bench.totalLoaded / 1024 + " KB, model " + bench.modelBytes / 1024 + " KB";
        }
        return "Heap " + bench.totalLoaded / 1024 + " KB, model needs >= " + bench.modelMinBytes / 1024 + " KB";
    }

    /** 2.3E-7 style: two significant digits (CLDC has no String.format). */
    static String sci(float v) {
        if (v == 0f) return "0";
        if (v != v || Float.isInfinite(v)) return String.valueOf(v);
        String sign = v < 0 ? "-" : "";
        double a = Math.abs((double) v);
        int e = 0;
        while (a >= 10) {
            a /= 10;
            e++;
        }
        while (a < 1) {
            a *= 10;
            e--;
        }
        int t = (int) (a * 10 + 0.5);               // 10..100
        if (t >= 100) {
            t = 10;
            e++;
        }
        return sign + t / 10 + "." + t % 10 + (e == 0 ? "" : "E" + e);
    }

    private static String fit(String s, Font f, int width) {
        if (f.stringWidth(s) <= width) return s;
        while (s.length() > 1 && f.stringWidth(s + "..") > width) s = s.substring(0, s.length() - 1);
        return s + "..";
    }
}
