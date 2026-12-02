package rb;

import java.io.OutputStream;
import java.util.Enumeration;
import java.util.Vector;
import javax.microedition.io.Connector;
import javax.microedition.io.file.FileConnection;
import javax.microedition.io.file.FileSystemRegistry;

/** Writes the results file to the memory card (JSR-75). Kept separate so phones without JSR-75 still run. */
final class Saver {

    private Saver() { }

    /** Tries the memory card, then the phone's picture folders, then every drive. Returns the file URL. */
    static String save(String modelName, String text) throws Exception {
        return save(modelName, "", text);
    }

    /** As save(modelName, text), the file named rb_<modelName><suffix>_<n>.json (the suffix is never cut). */
    static String save(String modelName, String suffix, String text) throws Exception {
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

        String file = "rb_" + safe(modelName) + suffix + "_" + (System.currentTimeMillis() / 1000 % 1000000) + ".json";
        byte[] bytes = text.getBytes();
        StringBuffer errors = new StringBuffer();
        for (int i = 0; i < dirs.size(); i++) {
            String dir = (String) dirs.elementAt(i);
            String url = dir.endsWith("/") ? dir + file : dir + "/" + file;
            FileConnection fc = null;
            try {
                fc = (FileConnection) Connector.open(url, Connector.READ_WRITE);
                if (!fc.exists()) fc.create();
                OutputStream os = fc.openOutputStream();
                os.write(bytes);
                os.close();
                return url;
            } catch (SecurityException e) {
                throw new Exception("file access refused");
            } catch (Exception e) {
                errors.append(dir).append(": ").append(e.getMessage()).append("; ");
            } finally {
                if (fc != null) {
                    try {
                        fc.close();
                    } catch (Exception ignored) {
                        // nothing to do
                    }
                }
            }
        }
        throw new Exception(errors.length() > 0 ? errors.toString() : "no writable folder");
    }

    private static String safe(String s) {
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < s.length() && sb.length() < 20; i++) {
            char c = s.charAt(i);
            sb.append((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ? c : '_');
        }
        return sb.toString();
    }
}
