package rb;

import java.io.OutputStream;
import java.util.Enumeration;
import java.util.Vector;
import javax.microedition.io.Connector;
import javax.microedition.io.file.FileConnection;
import javax.microedition.io.file.FileSystemRegistry;

/**
 * Writes results files and Try it logs to the memory card (JSR-75). Kept separate so phones without
 * JSR-75 still run. With the phone folder on, files go to <card>/retrobench/<phone model>/, so one
 * card can collect the results of several phones; a phone that cannot make folders writes next to
 * them instead.
 */
final class Saver {

    /** The folder, on each drive, that holds one folder per phone. */
    static final String FOLDER = "retrobench/";

    private Saver() { }

    /**
     * Writes text to rb_<modelName><suffix>_<n>.json (the model name is shortened, the suffix never)
     * on the memory card, else the phone's picture folders, else any drive. Returns the file's URL.
     */
    static String save(String modelName, String suffix, String text, boolean phoneFolder) throws Exception {
        Vector dirs = new Vector();
        String[] props = {"fileconn.dir.memorycard", "fileconn.dir.photos", "fileconn.dir.graphics",
                "fileconn.dir.private"};
        for (int i = 0; i < props.length; i++) {
            String d = System.getProperty(props[i]);
            if (d != null && !dirs.contains(d)) dirs.addElement(d);
        }
        Enumeration roots = FileSystemRegistry.listRoots();
        while (roots.hasMoreElements()) {
            String d = "file:///" + roots.nextElement();
            if (!dirs.contains(d)) dirs.addElement(d);
        }

        String file = "rb_" + safe(modelName, 20) + suffix + "_" + (System.currentTimeMillis() / 1000 % 1000000) + ".json";
        byte[] bytes = text.getBytes();
        StringBuffer errors = new StringBuffer();
        for (int i = 0; i < dirs.size(); i++) {
            String dir = (String) dirs.elementAt(i);
            if (!dir.endsWith("/")) dir += "/";
            if (phoneFolder) {
                String own = dir + FOLDER + phoneName() + "/";
                if (folder(dir + FOLDER) && folder(own) && write(own + file, bytes, errors)) return own + file;
            }
            if (write(dir + file, bytes, errors)) return dir + file;
        }
        throw new Exception(errors.length() > 0 ? errors.toString() : "no writable folder");
    }

    /** The phone's model, from microedition.platform ("Nokia6600i-1c/36.16" -> "Nokia6600i-1c"). */
    static String phoneName() {
        String p = System.getProperty("microedition.platform");
        if (p == null) return "phone";
        int cut = p.indexOf('/');
        String name = safe(cut > 0 ? p.substring(0, cut) : p, 32);
        return name.length() > 0 ? name : "phone";
    }

    /** True if the folder (a URL ending in /) exists or could be made. */
    private static boolean folder(String url) throws Exception {
        FileConnection fc = null;
        try {
            fc = (FileConnection) Connector.open(url, Connector.READ_WRITE);
            if (!fc.exists()) fc.mkdir();
            return true;
        } catch (SecurityException e) {
            throw new Exception("file access refused");
        } catch (Exception e) {
            return false;
        } finally {
            close(fc);
        }
    }

    private static boolean write(String url, byte[] bytes, StringBuffer errors) throws Exception {
        FileConnection fc = null;
        try {
            fc = (FileConnection) Connector.open(url, Connector.READ_WRITE);
            if (!fc.exists()) fc.create();
            OutputStream os = fc.openOutputStream();
            os.write(bytes);
            os.close();
            return true;
        } catch (SecurityException e) {
            throw new Exception("file access refused");
        } catch (Exception e) {
            errors.append(url).append(": ").append(e.getMessage()).append("; ");
            return false;
        } finally {
            close(fc);
        }
    }

    private static void close(FileConnection fc) {
        if (fc == null) return;
        try {
            fc.close();
        } catch (Exception ignored) {
            // nothing to do
        }
    }

    /** Letters, digits, - and _ only (others become _), at most max characters. */
    private static String safe(String s, int max) {
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < s.length() && sb.length() < max; i++) {
            char c = s.charAt(i);
            boolean ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
            sb.append(ok ? c : '_');
        }
        return sb.toString();
    }
}
