package kp;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Vector;
import javax.microedition.lcdui.*;

/**
 * "Try it", after the benchmark: classify a camera snapshot or a photo from the phone's files with
 * the jar's own model, and show the answer and how long it took. Before every picture the free memory
 * is checked (a decoded picture takes 4 bytes per pixel), so a picture that does not fit is explained
 * instead of crashing the app. The camera (Camera, JSR-135) and the files (Card, JSR-75) are loaded by
 * name only when used: phones without them still run the benchmark. Each try is saved as
 * kp_<name>_try_<n>.json (format "keypadml-tryit").
 */
public final class TryIt implements CommandListener {

    /** The camera: implemented by Camera. */
    public interface Snapper {
        void open(String locator, Canvas view) throws Exception;

        byte[] snap(String type) throws Exception;

        void close();
    }

    /** Folders and photos: implemented by Card. */
    public interface Files {
        /** Folders (ending in /) and photos in dir, or the drives when dir is null. */
        Vector list(String dir) throws IOException;

        /** Opens a file; size[0] (if size is not null) gets its length from the same connection. */
        InputStream open(String url, long[] size) throws IOException;

        /** Where photos may be, by name: {label, folder url} items (phone photos, memory card, drives). */
        Vector places();
    }

    /** Newer Nokia Series 40 phones take snapshots only through capture://image, others through capture://video. */
    static final String[] LOCATORS = {"capture://image", "capture://video"};
    /** Snapshot sizes asked for, smallest first. */
    static final int[][] SIZES = {{160, 120}, {320, 240}, {640, 480}};
    /** Memory kept free on top of the picture: the screens, the answer and a little room for the phone. */
    static final int MARGIN = 48 * 1024;
    /** Digit models: photos with more pixels than this are taken as camera photos (centre square only). */
    static final int BIG_PHOTO = 800 * 600;

    // Priorities after the benchmark's own commands (1-3), camera first, then photo, side by side.
    private final Command cameraCmd = new Command("Camera", "Try it: camera", Command.SCREEN, 4);
    private final Command photoCmd = new Command("Load photo", "Try it: load photo", Command.SCREEN, 5);
    private final Command snapCmd = new Command("Snap", Command.OK, 1);
    private final Command openCmd = new Command("Open", Command.OK, 1);
    private final Command backCmd = new Command("Back", Command.BACK, 1);

    private final Display display;
    private final Displayable home;
    private final Bench bench;
    private final String[] classes;
    private final int c, h, w;
    private final boolean hasCamera, hasPhotos;

    // Written by the worker thread, read by the UI thread.
    private volatile boolean busy;
    private volatile Snapper cam;
    private volatile Canvas finder;
    private volatile List browser;
    private volatile Vector entries;

    private Net net;
    private int locator;                 // the first locator worth trying (the one that worked last time)
    private int snapW, snapH;
    private Files files;
    private String dir;                  // the folder shown (and opened first next time); null: the places

    /** The picture, only until it is resized (then dropped before the model runs): its rows and size. */
    private Photo.Rows picture;
    private int picW, picH;
    /** The photo file, open while the decoder reads it (big photos are decoded while they are resized). */
    private InputStream pictureFile;
    /** How the picture was read, for the answer screen and the log. */
    private String how;
    /** Digit models: use the centre square of the picture (camera snapshots and big photos). */
    private boolean cropCentre;

    /** The current try, for its log: "camera" or "photo" (null: none), its steps, when it began. */
    private String source;
    private final StringBuffer steps = new StringBuffer();
    private long began;

    TryIt(Display display, Displayable home, Bench bench, String[] classes) {
        this.display = display;
        this.home = home;
        this.bench = bench;
        this.classes = classes;
        c = bench.inputShape[0];
        h = bench.inputShape[1];
        w = bench.inputShape[2];
        hasCamera = System.getProperty("microedition.media.version") != null
                && !"false".equals(System.getProperty("supports.video.capture"));
        hasPhotos = System.getProperty("microedition.io.file.FileConnection.version") != null;
    }

    /** True if the jar was made with photo= for image inputs and the phone has a camera or file access. */
    static boolean possible(Bench bench) {
        int[] s = bench.inputShape;
        return s != null && s.length == 3 && (s[0] == 1 || s[0] == 3)
                && bench.photoMean != null && bench.photoStd != null
                && bench.photoMean.length >= s[0] && bench.photoStd.length >= s[0]
                && (System.getProperty("microedition.media.version") != null
                || System.getProperty("microedition.io.file.FileConnection.version") != null);
    }

    /** Adds the Try it commands to a screen whose listener passes them on to commandAction. */
    void addCommands(Displayable d) {
        if (hasCamera) d.addCommand(cameraCmd);
        if (hasPhotos) d.addCommand(photoCmd);
    }

    boolean owns(Command cmd) {
        return cmd == cameraCmd || cmd == photoCmd;
    }

    public void commandAction(Command cmd, Displayable d) {
        if (busy) return;                       // one step at a time: keys wait until it is done
        if (cmd == cameraCmd) {
            work(new Job() {
                public void run() throws Exception {
                    startCamera();
                }
            });
        } else if (cmd == photoCmd) {
            work(new Job() {
                public void run() throws Exception {
                    startPhotos();
                }
            });
        } else if (cmd == snapCmd) {
            snap();
        } else if (cmd == openCmd && d == browser) {
            int i = browser.getSelectedIndex();
            if (i < 0) return;
            final String[] item = (String[]) entries.elementAt(i);
            work(new Job() {
                public void run() throws Exception {
                    if (item[1] == null) places();
                    else if (item[1].endsWith("/")) browse(item[1]);
                    else picked(item[1], item[0]);
                }
            });
        } else if (cmd == backCmd) {
            if (d == finder) {
                closeCamera();
                source = null;                  // the camera try ends without a picture: nothing to log
                display.setCurrent(home);
            } else if (d == browser && dir != null) {
                final String up = parent(dir);
                work(new Job() {
                    public void run() throws Exception {
                        if (up == null) places();
                        else browse(up);
                    }
                });
            } else {
                display.setCurrent(home);
            }
        }
    }

    // ---------------------------------------------------------------- camera

    private void startCamera() throws Exception {
        begin("camera");
        status("Starting the camera...");
        loadModel();
        chooseSnapshotSize();
        note("snapshot size asked " + snapW + "x" + snapH);
        if (cam == null) cam = (Snapper) Class.forName("kp.Camera").newInstance();
        Canvas view = new Canvas() {
            protected void paint(Graphics g) {
                g.setColor(0);
                g.fillRect(0, 0, getWidth(), getHeight());
                g.setColor(0xFFFFFF);
                g.drawString("Snap: centre key", getWidth() / 2, getHeight() - 2, Graphics.BOTTOM | Graphics.HCENTER);
            }

            protected void keyPressed(int key) {
                if (getGameAction(key) == FIRE) snap();
            }
        };
        view.addCommand(snapCmd);
        view.addCommand(backCmd);
        view.setCommandListener(this);
        finder = view;
        display.setCurrent(view);
        StringBuffer errors = new StringBuffer();
        for (int i = locator; i < LOCATORS.length; i++) {
            try {
                cam.open(LOCATORS[i], view);
                locator = i;
                note("camera open: " + LOCATORS[i]);
                return;
            } catch (SecurityException e) {
                throw e;                        // the user said no: do not ask again
            } catch (Exception e) {
                errors.append(LOCATORS[i]).append(": ").append(e.getMessage()).append("; ");
            }
        }
        throw new Exception("the camera did not open (" + errors + ")");
    }

    /** Memory a snapshot of this many pixels needs: decoded (4 bytes a pixel), its encoded bytes, the margin. */
    private static long snapshotBytes(int pixels) {
        return 4L * pixels + pixels / 2 + MARGIN;
    }

    /**
     * The smallest snapshot that covers the input (digit models: the largest, as the digit is found in
     * it), or the largest smaller one that fits in memory.
     */
    private void chooseSnapshotSize() {
        int want = SIZES.length - 1;
        if (!bench.photoDigits) {
            for (int i = SIZES.length - 1; i >= 0; i--) if (Math.min(SIZES[i][0], SIZES[i][1]) >= Math.max(h, w)) want = i;
        }
        for (int i = want; i >= 0; i--) {
            if (fits(snapshotBytes(SIZES[i][0] * SIZES[i][1]))) {
                snapW = SIZES[i][0];
                snapH = SIZES[i][1];
                return;
            }
        }
        throw new OutOfMemoryError("a camera picture does not fit next to this model: even "
                + SIZES[0][0] + "x" + SIZES[0][1] + " needs " + snapshotBytes(SIZES[0][0] * SIZES[0][1]) / 1024
                + " KB, " + free() / 1024 + " KB are free");
    }

    private void snap() {
        if (busy || cam == null) return;
        work(new Job() {
            public void run() throws Exception {
                try {
                    long t0 = System.currentTimeMillis();
                    byte[] jpeg = takeSnapshot();
                    long t1 = System.currentTimeMillis();
                    closeCamera();
                    status("Predicting...");
                    int[] size = Photo.size(new ByteArrayInputStream(jpeg));
                    if (size == null) throw new Exception("the camera gave a picture this app cannot read");
                    note("picture " + size[0] + "x" + size[1] + ", snapshot " + (t1 - t0) + " ms");
                    need(size, 0, "This camera picture");
                    long t2 = System.currentTimeMillis();
                    cropCentre = true;
                    use(Image.createImage(jpeg, 0, jpeg.length), "whole");
                    jpeg = null;
                    answer("Snapshot", t1 - t0, t2, t0);
                } finally {
                    closeCamera();
                }
            }
        });
    }

    /** Tries each snapshot format; if none works with this locator, the next locator. */
    private byte[] takeSnapshot() throws Exception {
        StringBuffer errors = new StringBuffer();
        for (int i = locator; i < LOCATORS.length; i++) {
            if (i != locator) {
                try {
                    cam.open(LOCATORS[i], finder);
                } catch (SecurityException e) {
                    throw e;
                } catch (Exception e) {
                    errors.append(LOCATORS[i]).append(": ").append(e.getMessage()).append("; ");
                    continue;
                }
            }
            String[] types = snapshotTypes(snapW, snapH);
            for (int k = 0; k < types.length; k++) {
                try {
                    byte[] b = cam.snap(types[k]);
                    if (b != null && b.length > 0) {
                        locator = i;
                        note("snapshot " + LOCATORS[i] + " '" + types[k] + "': " + b.length + " bytes");
                        return b;
                    }
                } catch (SecurityException e) {
                    throw e;                    // the user said no: do not ask again for the other formats
                } catch (Exception e) {
                    // Only the first format's error is kept: it says why this locator gives no snapshot.
                    if (k == 0) errors.append(LOCATORS[i]).append(": ").append(e.getMessage()).append("; ");
                }
            }
        }
        throw new Exception("the camera took no picture (" + errors + ")");
    }

    /**
     * Snapshot formats to try in order: JPEG in Nokia Series 40 spelling (encoding=image/jpeg) and in
     * JSR-135 spelling (encoding=jpeg) at the chosen size, the same for PNG, JPEG at the camera's own
     * size, then the phone's default format (null).
     */
    static String[] snapshotTypes(int sw, int sh) {
        String size = "&width=" + sw + "&height=" + sh;
        return new String[] {"encoding=image/jpeg" + size, "encoding=jpeg" + size, "encoding=image/png" + size,
                "encoding=png" + size, "encoding=jpeg", null};
    }

    private void closeCamera() {
        Snapper s = cam;
        if (s != null) s.close();
    }

    // ---------------------------------------------------------------- photos

    private void startPhotos() throws Exception {
        status("Opening the folders...");
        if (files == null) files = (Files) Class.forName("kp.Card").newInstance();
        if (dir != null) {
            try {
                browse(dir);                    // where the last photo was
                return;
            } catch (Exception e) {
                // the folder is gone (e.g. the memory card was removed): start from the places
            }
        }
        places();
    }

    /** The first screen: phone photos, memory card, drives. */
    private void places() {
        show(null, "Photos: where?", files.places());
    }

    /** A folder: "[ Up ]", then its folders and photos. */
    private void browse(String folder) throws IOException {
        Vector names = files.list(folder);
        Vector items = new Vector();
        String up = parent(folder);
        items.addElement(new String[] {"[ Up ]", up});
        for (int i = 0; i < names.size(); i++) {
            String name = (String) names.elementAt(i);
            items.addElement(new String[] {name, folder + name});
        }
        show(folder, folder.substring(folder.lastIndexOf('/', folder.length() - 2) + 1), items);
    }

    private void show(String folder, String title, Vector items) {
        dir = folder;
        List list = new List(title, List.IMPLICIT);
        for (int i = 0; i < items.size(); i++) list.append(((String[]) items.elementAt(i))[0], null);
        list.addCommand(openCmd);
        list.addCommand(backCmd);
        list.setSelectCommand(openCmd);
        list.setCommandListener(this);
        entries = items;
        browser = list;
        display.setCurrent(list);
    }

    /** The folder above ("file:///E:/a/" -> "file:///E:/"), or null above a drive (then the places). */
    static String parent(String folder) {
        int cut = folder.lastIndexOf('/', folder.length() - 2);
        return cut > 7 ? folder.substring(0, cut + 1) : null;
    }

    private void picked(String url, String entry) throws Exception {
        begin("photo");
        status("Predicting...");
        loadModel();
        long t0 = System.currentTimeMillis();
        String low = entry.toLowerCase();
        boolean jpeg = low.endsWith(".jpg") || low.endsWith(".jpeg");
        long[] len = new long[1];
        InputStream in;
        try {
            in = files.open(url, len);              // the size and the data from one file access
        } catch (OutOfMemoryError e) {              // a phone that reads whole files into memory
            throw new OutOfMemoryError("the phone ran out of memory opening this file. Use a smaller copy of it.");
        }
        long bytes = len[0];
        note("photo " + url + ": " + bytes + " bytes");
        try {
            if (!jpeg) {
                int[] size = Photo.size(in);
                in.close();
                in = null;
                if (size == null) throw new Exception(entry + " is not a JPEG or PNG picture this app can read");
                note("picture " + size[0] + "x" + size[1]);
                cropCentre = (long) size[0] * size[1] > BIG_PHOTO;
                need(size, bytes, "This photo");    // too big: says how big a picture fits
                openWhole(url);
            } else {
                Jpeg j;
                try {
                    j = new Jpeg(in);               // one pass over the header: size, thumbnail, tables
                } catch (IOException e) {
                    throw new Exception(entry + ": " + e.getMessage());
                }
                int[] size = {j.fullWidth, j.fullHeight};
                cropCentre = (long) size[0] * size[1] > BIG_PHOTO;
                note("picture " + size[0] + "x" + size[1] + ", EXIF thumbnail " + (j.thumbnail != null ? "yes" : "none")
                        + (j.problem != null ? ", " + j.problem : ""));
                if (fits(4L * size[0] * size[1] + bytes + MARGIN)) {
                    in.close();
                    in = null;
                    openWhole(url);
                } else if (openBig(j, in, size)) {
                    in = null;                      // the decoder reads on from it; closed after resizing
                }
            }
        } finally {
            if (in != null) in.close();
        }
        answer(null, 0, t0, t0);
    }

    private void openWhole(String url) throws IOException {
        InputStream in = files.open(url, null);
        try {
            use(Image.createImage(in), "whole");
        } finally {
            in.close();
        }
    }

    /**
     * A JPEG too big to decode whole (its header already read by j from in): the EXIF thumbnail if
     * it covers the input, else j decodes on from in at 1/2, 1/4 or 1/8 size (the smallest picture
     * that still covers the input, smaller if memory is short), else the thumbnail anyway. Returns
     * true if the decoder keeps reading in.
     */
    private boolean openBig(Jpeg j, InputStream in, int[] size) throws Exception {
        int target = bench.photoDigits ? Digits.MAX_SIDE : Math.max(h, w), shortSide = Math.min(size[0], size[1]);
        byte[] thumb = j.thumbnail;
        int[] ts = thumb != null ? Photo.size(new ByteArrayInputStream(thumb)) : null;
        if (ts == null) thumb = null;
        if (thumb != null && Math.min(ts[0], ts[1]) >= target) {
            use(Image.createImage(thumb, 0, thumb.length), "thumbnail " + ts[0] + "x" + ts[1] + " from the photo");
            return false;
        }
        String why = j.problem;
        if (why == null) {
            int scale = 2;                          // never 1: the photo did not fit whole
            for (int s = 8; s >= 2; s /= 2) {
                if ((shortSide + s - 1) / s >= target) {
                    scale = s;                      // the smallest picture that still covers the input
                    break;
                }
            }
            while (scale <= 8 && !fits(Jpeg.memory(size[0], scale) + 4L * ((size[0] + scale - 1) / scale) + MARGIN)) {
                scale *= 2;
            }
            if (scale <= 8) {
                j.start(scale);
                pictureFile = in;
                picture = j;
                picW = j.width;
                picH = j.height;
                how = "read at 1/" + scale + " size (" + j.width + "x" + j.height + ")";
                note("decoder: 1/" + scale + ", " + j.width + "x" + j.height);
                return true;
            }
            why = "not enough memory to decode it even at 1/8 size";
        }
        note("decoder: " + why);
        if (thumb != null) {
            use(Image.createImage(thumb, 0, thumb.length), "thumbnail " + ts[0] + "x" + ts[1] + " from the photo ("
                    + why + ")");
            return false;
        }
        throw new Exception("this photo (" + size[0] + "x" + size[1] + ") is too big to open whole, and " + why
                + ". Use a smaller copy of it.");
    }

    /** Takes a decoded picture as the source of the next answer; read says how it was obtained. */
    private void use(final Image img, String read) {
        final int pw = img.getWidth();
        picture = new Photo.Rows() {
            public void row(int y, int[] argb) {
                img.getRGB(argb, 0, pw, 0, y, pw, 1);
            }
        };
        picW = pw;
        picH = img.getHeight();
        how = read;
        if (!read.equals("whole")) note("using " + read);
    }

    private void dropPicture() {
        picture = null;
        if (pictureFile != null) {
            try {
                pictureFile.close();
            } catch (Throwable e) {
                // the file is not needed any more
            }
        }
        pictureFile = null;
    }

    // ---------------------------------------------------------------- the model and the answer

    private void loadModel() throws IOException {
        if (net != null) return;
        bench.releaseInputs();                  // the benchmark's test inputs: the results file is saved
        System.gc();
        try {
            net = new Net(new Parts(getClass(), "/model.bin", bench.modelParts));
        } catch (OutOfMemoryError e) {
            throw new OutOfMemoryError("the model does not fit in memory again after the benchmark");
        }
    }

    /**
     * picture -> input -> model -> answer screen and log. first: the name of the picture-taking step
     * ("Snapshot"), shown with firstMs, or null when there is none (a photo); decodeStart: when
     * decoding began; t0: when the user asked.
     */
    private void answer(String first, long firstMs, long decodeStart, long t0) throws Exception {
        float[] in = net.input();
        int[] argb;
        int pw, ph;
        if (bench.photoDigits) {
            float[] digit = digitInput();           // MNIST-style: white digit on black, values 0..1
            float mul = 1f / bench.photoStd[0], add = bench.photoMean[0] / bench.photoStd[0];
            argb = new int[digit.length];
            for (int i = 0; i < digit.length; i++) {
                in[i] = digit[i] * mul - add;
                int v = (int) (digit[i] * 255);
                argb[i] = 0xFF000000 | (v << 16) | (v << 8) | v;
            }
            pw = w;
            ph = h;
        } else {
            Photo.prepare(picture, picW, picH, c, h, w, bench.photoMean, bench.photoStd, in);
            dropPicture();                      // only the input is needed now: free the picture for the model
            int[] tsize = new int[2];
            argb = Photo.picture(in, c, h, w, bench.photoMean, bench.photoStd, 96, tsize);
            pw = tsize[0];
            ph = tsize[1];
        }
        long t1 = System.currentTimeMillis();
        float[] out = net.run(in);
        long t2 = System.currentTimeMillis();
        int n = net.outputSize;
        int[] order = new int[n];
        float[] sorted = new float[n];
        Bench.top(out, n, order, sorted);
        float[] probs = new float[n];
        String[] labels = new String[n];
        for (int i = 0; i < n; i++) {
            probs[order[i]] = sorted[i];
            labels[i] = name(i);
        }
        int k = Math.min(3, n);
        int[] cls = new int[k];
        float[] prob = new float[k];
        System.arraycopy(order, 0, cls, 0, k);
        System.arraycopy(sorted, 0, prob, 0, k);

        StringBuffer sb = new StringBuffer();
        if (first != null) sb.append(first.toLowerCase()).append(' ').append(seconds(firstMs)).append(", ");
        sb.append("preparing ").append(seconds(t1 - decodeStart)).append(", model ").append(seconds(t2 - t1));
        AnswerCanvas page = new AnswerCanvas(bench.name, argb, pw, ph, labels, probs, sb.toString(), "Saving...");
        done(page);
        page.setFooter(save(answerFields(cls, prob, firstMs, t1 - decodeStart, t2 - t1, t2 - t0)));
    }

    /**
     * Digit models: the picture (its centre square for camera snapshots and big photos), shrunk to a
     * grey copy of at most Digits.MAX_SIDE pixels, then made into an MNIST-style digit by Digits.
     */
    private float[] digitInput() throws Exception {
        int x0 = 0, y0 = 0, cw = picW, ch = picH;
        if (cropCentre) {
            int[] sq = Digits.centerSquare(picW, picH, Digits.CAMERA_CROP);
            x0 = sq[0];
            y0 = sq[1];
            cw = sq[2];
            ch = sq[2];
        }
        Digits.Shrinker shrink = new Digits.Shrinker(cw, ch, Digits.MAX_SIDE);
        int[] row = new int[picW];
        int[] part = cw == picW ? row : new int[cw];
        for (int y = 0; y < y0 + ch; y++) {
            picture.row(y, row);
            if (y < y0) continue;
            if (part != row) System.arraycopy(row, x0, part, 0, cw);
            shrink.addRow(part);
        }
        dropPicture();
        note("digit: " + (cropCentre ? "centre " + cw + "x" + ch + ", " : "") + "grey " + shrink.w + "x" + shrink.h);
        float[] digit = Digits.toMnist(shrink.gray, shrink.w, shrink.h);
        if (digit == null) {
            throw new Exception("no digit found in the picture. Write it large with a dark pen, fill the middle of"
                    + " the picture, and use good light");
        }
        return digit;
    }

    /** The answer's part of the log: classes and probabilities, picture, how it was read, times. */
    private String answerFields(int[] cls, float[] prob, long pictureMs, long preparingMs, long modelMs, long totalMs) {
        StringBuffer sb = new StringBuffer("\"answer\": [");
        for (int i = 0; i < cls.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append("{\"class\": ").append(quote(name(cls[i]))).append(", \"p\": ").append(prob[i]).append('}');
        }
        sb.append("],\n  \"picture\": [").append(picW).append(", ").append(picH).append("],\n  \"read\": ").append(quote(how));
        sb.append(",\n  \"ms\": {\"picture\": ").append(pictureMs).append(", \"preparing\": ").append(preparingMs)
                .append(", \"model\": ").append(modelMs).append(", \"total\": ").append(totalMs).append("},\n  \"error\": null");
        return sb.toString();
    }

    private String name(int k) {
        return classes != null && k < classes.length ? classes[k] : "class " + k;
    }

    private static int percent(float p) {
        return (int) (p * 100 + 0.5f);
    }

    static String seconds(long ms) {
        return ms / 1000 + "." + (ms % 1000) / 100 + " s";
    }

    // ---------------------------------------------------------------- the log of each try

    private void begin(String what) {
        source = what;
        steps.setLength(0);
        began = System.currentTimeMillis();
    }

    /** A step of this try, with the milliseconds since it began and the free memory. */
    private void note(String s) {
        if (steps.length() > 0) steps.append(",\n    ");
        steps.append(quote((System.currentTimeMillis() - began) + " ms, free " + free() / 1024 + " KB: " + s));
    }

    /**
     * Writes this try to the phone's files (JSON, format "keypadml-tryit") and ends it; returns a
     * line for the screen ("" when the phone has no file access).
     */
    private String save(String fields) {
        if (!hasPhotos) return "";
        String text = "{\n  \"format\": \"keypadml-tryit\",\n  \"version\": 1,\n  \"name\": " + quote(bench.name)
                + ",\n  \"model_id\": " + quote(bench.modelId) + ",\n  \"platform\": "
                + quote(String.valueOf(System.getProperty("microedition.platform"))) + ",\n  \"source\": " + quote(source)
                + ",\n  \"input_shape\": [" + c + ", " + h + ", " + w + "],\n  \"heap_total\": "
                + Runtime.getRuntime().totalMemory() + ",\n  \"heap_free\": " + free() + ",\n  \"steps\": [\n    " + steps
                + "\n  ],\n  " + fields + "\n}\n";
        source = null;                          // saved once: a later failure outside a try is not logged
        try {
            String url = Saver.save(bench.name, "_try", text, bench.phoneFolder);
            return "Saved: " + url.substring(url.lastIndexOf('/') + 1);
        } catch (Throwable e) {
            return "Not saved: " + e.getMessage();
        }
    }

    static String quote(String s) {
        StringBuffer sb = new StringBuffer(s.length() + 2).append('"');
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '"' || ch == '\\') sb.append('\\').append(ch);
            else if (ch < 32) sb.append(' ');
            else sb.append(ch);
        }
        return sb.append('"').toString();
    }

    // ---------------------------------------------------------------- memory, screens, errors

    /** Free memory now (without forcing a collection: that takes time on old phones). */
    private static long free() {
        return Runtime.getRuntime().freeMemory();
    }

    /** True if `bytes` can be allocated now (also right on phones whose heap grows when needed). */
    private static boolean fits(long bytes) {
        if (bytes > 64L * 1024 * 1024) return false;    // more than any Java ME heap: refuse without allocating
        try {                                           // the VM collects garbage itself before failing
            byte[] probe = new byte[(int) bytes];
            probe[0] = 1;
            return true;
        } catch (OutOfMemoryError e) {
            return false;
        }
    }

    /** Refuses a picture that would not fit: it says how big a picture fits instead. */
    private static void need(int[] size, long fileBytes, String what) {
        long bytes = 4L * size[0] * size[1] + fileBytes + MARGIN;
        if (fits(bytes)) return;
        long room = (free() - fileBytes - MARGIN) / 4;            // pixels that would fit
        String fit = room > 0 ? ", pictures up to about " + isqrt(room * 4 / 3) + "x" + isqrt(room * 3 / 4) + " do" : "";
        throw new OutOfMemoryError(what + " is " + size[0] + "x" + size[1] + ": it needs about " + bytes / 1024
                + " KB of memory and does not fit" + fit + ". Use a smaller copy of it.");
    }

    private static long isqrt(long v) {
        return (long) Math.sqrt((double) Math.max(0, v));
    }

    /** A waiting screen: the text and a running bar the phone animates by itself. */
    private void status(String text) {
        Form f = new Form("Try it");
        f.append(new StringItem(null, text));
        f.append(new Gauge(null, false, Gauge.INDEFINITE, Gauge.CONTINUOUS_RUNNING));
        display.setCurrent(f);
    }

    private void done(Displayable d) {
        addCommands(d);
        d.addCommand(backCmd);
        d.setCommandListener(this);
        display.setCurrent(d);
    }

    private interface Job {
        void run() throws Exception;
    }

    /** Runs a step in its own thread (never on the UI thread); any failure becomes a message. */
    private void work(final Job r) {
        if (busy) return;
        busy = true;
        new Thread() {
            public void run() {
                try {
                    r.run();
                } catch (Throwable e) {
                    fail(e);
                } finally {
                    busy = false;
                }
            }
        }.start();
    }

    private void fail(Throwable e) {
        dropPicture();
        closeCamera();
        System.gc();
        String m = e.getMessage();
        Form f = new Form("Try it");
        if (e instanceof OutOfMemoryError) {
            f.append("Not enough memory: " + (m != null ? m : "the picture and the model do not fit together") + "\n");
        } else if (e instanceof SecurityException) {
            f.append("The phone refused access" + (m != null ? " (" + m + ")" : "") + ". Allow it when asked.\n");
        } else {
            f.append("Did not work: " + (m != null ? m : e.toString()) + "\n");
        }
        done(f);
        if (source != null) {
            note("error: " + e);
            String saved = save("\"answer\": null,\n  \"error\": " + quote(e.toString()));
            if (saved.length() > 0) f.append(saved);
        }
    }
}
