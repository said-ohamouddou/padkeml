package rb;

import java.io.DataInputStream;
import java.io.InputStream;
import javax.microedition.lcdui.*;
import javax.microedition.midlet.MIDlet;

/** Phone UI: Start runs the benchmark, saves the JSON results file and opens the results page. */
public class BenchMIDlet extends MIDlet implements CommandListener, Bench.Listener {

    private final Command start = new Command("Start", Command.SCREEN, 1);
    private final Command saveAgain = new Command("Save again", Command.SCREEN, 2);
    private final Command showAll = new Command("Show file", Command.SCREEN, 3);
    private final Command showPage = new Command("Results", Command.SCREEN, 1);
    private final Command back = new Command("Back", Command.BACK, 1);
    private final Command exit = new Command("Exit", Command.EXIT, 4);

    private Display display;
    private Form main;
    private StringItem status;
    private Gauge gauge;
    private Bench bench;
    private TryIt tryIt;
    private boolean running;

    protected void startApp() {
        if (display != null) return;
        display = Display.getDisplay(this);
        bench = new Bench();
        String note;
        try {
            bench.configure(resource("/bench.cfg"));
            note = "Press Start to run " + bench.runs + " timed run(s) per input.\n"
                    + "Keep the phone idle while it runs.\n"
                    + "Progress shows every few seconds only, to keep the timings clean.";
        } catch (Exception e) {
            note = "Bad bench.cfg: " + e;
        }
        main = new Form("retrobench");
        try {
            main.append(new ImageItem(null, Image.createImage("/rb/icon.png"),
                    Item.LAYOUT_CENTER | Item.LAYOUT_NEWLINE_AFTER, "retrobench"));
        } catch (Exception e) {
            // no logo: not important
        }
        main.append(new StringItem(bench.name, null));
        status = new StringItem(null, note);
        main.append(status);
        main.addCommand(start);
        main.addCommand(exit);
        main.setCommandListener(this);
        display.setCurrent(main);
    }

    protected void pauseApp() { }

    protected void destroyApp(boolean unconditional) { }

    private InputStream resource(String path) {
        return getClass().getResourceAsStream(path);
    }

    public void commandAction(Command c, Displayable d) {
        if (tryIt != null && tryIt.owns(c)) {
            tryIt.commandAction(c, d);
        } else if (c == exit) {
            notifyDestroyed();
        } else if (c == start && !running) {
            running = true;
            main.removeCommand(start);
            gauge = new Gauge(null, false, 100, 0);
            main.append(gauge);
            new Thread() {
                public void run() {
                    runBench();
                }
            }.start();
        } else if (c == saveAgain) {
            new Thread() {
                public void run() {
                    status.setText(joinLines(bench.summary) + "\n" + save());
                }
            }.start();
        } else if (c == showPage) {
            showResults();
        } else if (c == showAll) {
            Form all = new Form("Results");
            try {
                all.append(bench.results);
            } catch (OutOfMemoryError e) {
                all.append("Not enough memory to show the file here; it is saved on the phone.");
            }
            all.addCommand(back);
            all.setCommandListener(this);
            display.setCurrent(all);
        } else if (c == back) {
            display.setCurrent(main);
        }
    }

    public void progress(String what, int done, int total) {
        status.setText(what + (total > 1 ? " " + done + "/" + total : ""));
        if (gauge != null) gauge.setValue(total > 0 ? done * 100 / total : 0);
    }

    /**
     * Waits until the screen has redrawn: callSerially runs after the pending repaints.
     * Then a short sleep, for phones that draw Forms on yet another thread.
     */
    public void settle() {
        final boolean[] done = new boolean[1];
        final Object lock = done;
        display.callSerially(new Runnable() {
            public void run() {
                synchronized (lock) {
                    done[0] = true;
                    lock.notify();
                }
            }
        });
        try {
            synchronized (lock) {
                long end = System.currentTimeMillis() + 2000;
                while (!done[0]) {
                    long left = end - System.currentTimeMillis();
                    if (left <= 0) break;
                    lock.wait(left);
                }
            }
            Thread.sleep(SETTLE_MS);
        } catch (InterruptedException e) {
            // carry on
        }
    }

    private static final long SETTLE_MS = 150;

    private void runBench() {
        try {
            Class c = getClass();
            bench.run(new Parts(c, "/model.bin", bench.modelParts), new Parts(c, "/inputs.bin", bench.inputsParts),
                    bench.refParts > 0 ? new Parts(c, "/ref.bin", bench.refParts) : null, this);
            String saved = save();
            if (gauge != null) main.delete(main.size() - 1);
            gauge = null;
            status.setText(joinLines(bench.summary) + "\n" + saved);
            main.addCommand(showPage);
            main.addCommand(showAll);
            main.addCommand(saveAgain);
            addTryIt();
            showResults();                                  // open the results page straight away
        } catch (OutOfMemoryError e) {
            Runtime rt = Runtime.getRuntime();
            status.setText("Out of memory. The model, its buffers and the inputs do not fit in this phone's Java heap ("
                    + rt.totalMemory() / 1024 + " KB). Try fewer or smaller inputs, or a smaller model.");
        } catch (Throwable e) {
            status.setText("Error: " + e);
        }
    }

    /**
     * After the benchmark: the Try it commands on the main screen, if the jar was made with photo= and the
     * phone has a camera or file access.
     */
    private void addTryIt() {
        if (!TryIt.possible(bench)) return;
        try {
            tryIt = new TryIt(display, main, bench, classNames());
            tryIt.addCommands(main);
        } catch (Throwable e) {
            tryIt = null;                                   // the benchmark is done and saved: just no Try it
        }
    }

    private void showResults() {
        new ResultsCanvas(display, main, bench, classNames()).show();
    }

    /** Class names from classes.bin (int count, then one UTF string each), or null. */
    private String[] classNames() {
        InputStream in = resource("/classes.bin");
        if (in == null) return null;
        try {
            DataInputStream d = new DataInputStream(in);
            String[] names = new String[d.readInt()];
            for (int i = 0; i < names.length; i++) names[i] = d.readUTF();
            return names;
        } catch (Exception e) {
            return null;
        } finally {
            try {
                in.close();
            } catch (Exception ignored) {
                // nothing to do
            }
        }
    }

    private String save() {
        if (System.getProperty("microedition.io.file.FileConnection.version") == null) {
            return "No file access on this phone: copy the numbers from 'Show file'.";
        }
        try {
            return "Saved: " + Saver.save(bench.name, "", bench.results, bench.phoneFolder);
        } catch (Throwable e) {
            return "Not saved (" + e.getMessage() + "). Use 'Save again' or 'Show file'.";
        }
    }

    private static String joinLines(String[] lines) {
        StringBuffer sb = new StringBuffer();
        for (int i = 1; i < lines.length; i++) sb.append(lines[i]).append('\n');   // [0] is the name
        return sb.toString();
    }
}
