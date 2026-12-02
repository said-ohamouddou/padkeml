package rb;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Vector;
import javax.microedition.lcdui.*;

/**
 * "Try it", after the benchmark: classify a camera snapshot or a photo from the memory card with the
 * jar's own model, and show the answer and how long it took. Before every picture the free memory is
 * checked (a decoded picture takes 4 bytes per pixel), so a picture that does not fit is explained
 * instead of crashing the app. The camera (Camera, JSR-135) and the files (Card, JSR-75) are loaded by
 * name only when used: phones without them still run the benchmark.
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

    /** Newer Nokia S40 phones take snapshots only through capture://image, others through capture://video. */
    static final String[] LOCATORS = {"capture://image", "capture://video"};
    /** Snapshot sizes asked for, smallest first. */
    static final int[][] SIZES = {{160, 120}, {320, 240}, {640, 480}};
    /** Memory kept free on top of the picture: the screens, the answer and a little room for the phone. */
    static final int MARGIN = 48 * 1024;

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

    private Net net;
    private Snapper cam;
    private int locator;                 // the first locator worth trying (the one that worked last time)
    private int snapW, snapH;
    private Canvas finder;
    private Files files;
    private String dir;                  // the folder shown (and opened first next time); null: the places
    private List browser;
    private Vector entries;
    private volatile boolean busy;
    /** The picture, only until it is resized (then dropped before the model runs): its rows and size. */
    private Photo.Rows picture;
    private int picW, picH;
    /** The photo file, open while the decoder reads it (big photos are decoded while they are resized). */
    private InputStream pictureFile;
    /** How the picture was read, for the answer screen and the log. */
    private String how;
    /** What happened in this try, saved to the memory card at the end (rb_<name>_try_<n>.json). */
    private final StringBuffer steps = new StringBuffer();
    private String source;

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

    /** True if the jar was made with photo= and the phone has a camera or file access. */
    static boolean possible(Bench bench) {
        int[] s = bench.inputShape;
        return bench.photoMean != null && s != null && s.length == 3 && (s[0] == 1 || s[0] == 3)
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
        } else if ((cmd == openCmd || cmd == List.SELECT_COMMAND) && d == browser) {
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
        if (cam == null) cam = (Snapper) Class.forName("rb.Camera").newInstance();
        finder = new Canvas() {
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
        finder.addCommand(snapCmd);
        finder.addCommand(backCmd);
        finder.setCommandListener(this);
        display.setCurrent(finder);
        StringBuffer errors = new StringBuffer();
        for (int i = locator; i < LOCATORS.length; i++) {
            try {
                cam.open(LOCATORS[i], finder);
                locator = i;
                note("camera open: " + LOCATORS[i]);
                return;
            } catch (Exception e) {
                errors.append(LOCATORS[i]).append(": ").append(e.getMessage()).append("; ");
            }
        }
        throw new Exception("the camera did not open (" + errors + ")");
    }

    /** The smallest snapshot that covers the input, or the largest smaller one that fits in memory. */
    private void chooseSnapshotSize() throws Exception {
        int want = SIZES.length - 1;
        for (int i = SIZES.length - 1; i >= 0; i--) if (Math.min(SIZES[i][0], SIZES[i][1]) >= Math.max(h, w)) want = i;
        for (int i = want; i >= 0; i--) {
            int pixels = SIZES[i][0] * SIZES[i][1];
            if (fits(4L * pixels + pixels / 2 + MARGIN)) {
                snapW = SIZES[i][0];
                snapH = SIZES[i][1];
                return;
            }
        }
        throw new OutOfMemoryError("a camera picture does not fit next to this model: even "
                + SIZES[0][0] + "x" + SIZES[0][1] + " needs " + (4 * SIZES[0][0] * SIZES[0][1] + MARGIN) / 1024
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
                } catch (Exception e) {
                    if (k == 0) errors.append(LOCATORS[i]).append(": ").append(e.getMessage()).append("; ");
                }
            }
        }
        throw new Exception("the camera took no picture (" + errors + ")");
    }

    /** Nokia S40 spelling (encoding=image/jpeg) first, then the standard one, then the phone's default. */
    static String[] snapshotTypes(int sw, int sh) {
        String size = "&width=" + sw + "&height=" + sh;
        return new String[] {"encoding=image/jpeg" + size, "encoding=jpeg" + size, "encoding=image/png" + size,
                "encoding=png" + size, "encoding=jpeg", null};
    }

    private void closeCamera() {
        if (cam != null) cam.close();
    }

    // ---------------------------------------------------------------- photos

    private void startPhotos() throws Exception {
        status("Opening the folders...");
        if (files == null) files = (Files) Class.forName("rb.Card").newInstance();
        if (dir != null) {
            try {
                browse(dir);                    // where the last photo was
                return;
            } catch (Exception e) {
                // gone (card out?): the places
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
        items.addElement(new String[] {"[ Up ]", parent(folder)});
        for (int i = 0; i < names.size(); i++) {
            String name = (String) names.elementAt(i);
            items.addElement(new String[] {name, folder + name});
        }
        show(folder, folder.substring(folder.lastIndexOf('/', folder.length() - 2) + 1), items);
    }

    private void show(String folder, String title, Vector items) {
        dir = folder;
        entries = items;
        browser = new List(title, List.IMPLICIT);
        for (int i = 0; i < items.size(); i++) browser.append(((String[]) items.elementAt(i))[0], null);
        browser.addCommand(openCmd);
        browser.addCommand(backCmd);
        browser.setSelectCommand(openCmd);
        browser.setCommandListener(this);
        display.setCurrent(browser);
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
        answer("Opening the photo", 0, t0, t0);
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
        int target = Math.max(h, w), shortSide = Math.min(size[0], size[1]);
        byte[] thumb = j.thumbnail;
        int[] ts = thumb != null ? Photo.size(new java.io.ByteArrayInputStream(thumb)) : null;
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

    /** Takes a decoded picture as the source of the next answer. */
    private void use(final Image img, String how) {
        final int pw = img.getWidth();
        picture = new Photo.Rows() {
            public void row(int y, int[] argb) {
                img.getRGB(argb, 0, pw, 0, y, pw, 1);
            }
        };
        picW = pw;
        picH = img.getHeight();
        this.how = how;
        if (!how.equals("whole")) note("using " + how);
    }

    private void dropPicture() {
        picture = null;
        if (pictureFile != null) {
            try {
                pictureFile.close();
            } catch (Throwable e) {
                // closing anyway
            }
        }
        pictureFile = null;
    }

    // ---------------------------------------------------------------- the model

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
     * picture -> input -> model -> answer screen. firstMs: the time to take the picture (0 for a photo);
     * decodeStart: when decoding began; t0: when the user asked.
     */
    private void answer(String first, long firstMs, long decodeStart, long t0) {
        float[] in = net.input();
        Photo.prepare(picture, picW, picH, c, h, w, bench.photoMean, bench.photoStd, in);
        dropPicture();                          // only the input is needed now: free the picture for the model
        int[] tsize = new int[2];
        int[] argb = Photo.picture(in, c, h, w, bench.photoMean, bench.photoStd, 96, tsize);
        long t1 = System.currentTimeMillis();
        float[] out = net.run(in);
        long t2 = System.currentTimeMillis();
        int k = Math.min(3, net.outputSize);
        int[] cls = new int[k];
        float[] prob = new float[k];
        Bench.top(out, net.outputSize, cls, prob);

        Form f = new Form("Try it");
        try {
            f.append(new ImageItem(null, Image.createRGBImage(argb, tsize[0], tsize[1], false),
                    Item.LAYOUT_CENTER | Item.LAYOUT_NEWLINE_AFTER, "what the model sees"));
        } catch (OutOfMemoryError e) {
            // the answer without its picture
        }
        argb = null;
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < k; i++) {
            sb.append(name(cls[i])).append("  ").append((int) (prob[i] * 100 + 0.5f)).append("%\n");
        }
        f.append(new StringItem(null, sb.toString()));
        sb.setLength(0);
        if (firstMs > 0) sb.append(first).append(' ').append(seconds(firstMs)).append(", ");
        sb.append("preparing ").append(seconds(t1 - decodeStart)).append(", model ").append(seconds(t2 - t1))
                .append(": ").append(seconds(t2 - t0)).append(" in all.\n");
        sb.append("Picture ").append(picW).append('x').append(picH)
                .append(how.equals("whole") ? "" : " (" + how + ")").append(", input ").append(w).append('x').append(h)
                .append(". Free memory ").append(free() / 1024).append(" KB.");
        f.append(new StringItem(null, sb.toString()));
        done(f);
        StringBuffer ans = new StringBuffer();
        for (int i = 0; i < k; i++) {
            ans.append(i > 0 ? ", " : "").append("{\"class\": ").append(quote(name(cls[i]))).append(", \"p\": ")
                    .append(prob[i]).append('}');
        }
        String saved = save("\"answer\": [" + ans + "],\n  \"picture\": [" + picW + ", " + picH + "],\n  \"read\": " + quote(how) + ",\n  \"ms\": {\"picture\": "
                + firstMs + ", \"preparing\": " + (t1 - decodeStart) + ", \"model\": " + (t2 - t1) + ", \"total\": "
                + (t2 - t0) + "},\n  \"error\": null");
        f.append(new StringItem(null, saved));
    }

    // ---------------------------------------------------------------- the log of each try

    private long began;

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

    /** Writes this try to the memory card (JSON, format "retrobench-tryit"); returns a line for the screen. */
    private String save(String fields) {
        if (!hasPhotos) return "";
        String text = "{\n  \"format\": \"retrobench-tryit\",\n  \"version\": 1,\n  \"name\": " + quote(bench.name)
                + ",\n  \"model_id\": " + quote(bench.modelId) + ",\n  \"platform\": "
                + quote(String.valueOf(System.getProperty("microedition.platform"))) + ",\n  \"source\": " + quote(source)
                + ",\n  \"input_shape\": [" + c + ", " + h + ", " + w + "],\n  \"heap_total\": "
                + Runtime.getRuntime().totalMemory() + ",\n  \"heap_free\": " + free() + ",\n  \"steps\": [\n    " + steps
                + "\n  ],\n  " + fields + "\n}\n";
        try {
            source = null;                      // saved once: a later failure outside a try is not logged
            String url = Saver.save(bench.name + "_try", text);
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

    private String name(int k) {
        return classes != null && k < classes.length ? classes[k] : "class " + k;
    }

    static String seconds(long ms) {
        return ms / 1000 + "." + (ms % 1000) / 100 + " s";
    }

    // ---------------------------------------------------------------- memory, screens, errors

    /** Free memory now (without forcing a collection: that takes time on old phones). */
    private static long free() {
        return Runtime.getRuntime().freeMemory();
    }

    /** True if `bytes` can be allocated now (also right on phones whose heap grows when needed). */
    private static boolean fits(long bytes) {
        if (bytes > 64L * 1024 * 1024) return false;          // no old phone has that much
        try {                                               // the phone collects garbage itself before failing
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

    private void done(Form f) {
        addCommands(f);
        f.addCommand(backCmd);
        f.setCommandListener(this);
        display.setCurrent(f);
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
            f.append(save("\"answer\": null,\n  \"error\": " + quote(e.toString())));
        }
    }
}
