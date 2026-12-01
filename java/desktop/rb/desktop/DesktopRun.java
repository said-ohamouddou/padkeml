package rb.desktop;

import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import rb.Bench;
import rb.Parts;

/**
 * Runs a benchmark jar's model on a desktop JVM (same Java code as the phone), to check
 * the export against PyTorch before going to the phone.
 * Usage: java -cp bench.jar:<this dir> rb.desktop.DesktopRun results.json
 */
public final class DesktopRun {

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("usage: DesktopRun <results file>");
            System.exit(2);
        }
        if (System.getProperty("microedition.platform") == null) {
            System.setProperty("microedition.platform", "desktop JVM " + System.getProperty("java.version")
                    + " (" + System.getProperty("os.name") + ")");
        }
        Bench bench = new Bench();
        bench.configure(res("/bench.cfg"));
        Class<?> c = DesktopRun.class;
        InputStream model = new Parts(c, "/model.bin", bench.modelParts);
        InputStream inputs = new Parts(c, "/inputs.bin", bench.inputsParts);
        InputStream ref = bench.refParts > 0 ? new Parts(c, "/ref.bin", bench.refParts) : null;
        bench.run(model, inputs, ref, new Bench.Listener() {
            public void progress(String what, int done, int total) {
                // quiet
            }

            public void settle() {
            }
        });
        OutputStream out = new FileOutputStream(args[0]);
        try {
            out.write(bench.results.getBytes("UTF-8"));
        } finally {
            out.close();
        }
        for (int i = 0; i < bench.summary.length; i++) System.out.println(bench.summary[i]);
    }

    private static InputStream res(String path) throws Exception {
        InputStream in = DesktopRun.class.getResourceAsStream(path);
        if (in == null) throw new Exception("missing " + path + " in the jar");
        return in;
    }
}
