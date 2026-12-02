package rb;

import java.io.IOException;
import java.io.InputStream;
import java.util.Enumeration;
import java.util.Vector;
import javax.microedition.io.Connector;
import javax.microedition.io.file.FileConnection;
import javax.microedition.io.file.FileSystemRegistry;

/**
 * The phone's folders and photos (JSR-75) for "Try it". Loaded by name only when a photo is picked,
 * so phones without JSR-75 still install and run the benchmark.
 */
public final class Card implements TryIt.Files {

    public Card() { }

    public Vector list(String dir) throws IOException {
        Vector out = new Vector();
        Enumeration e;
        FileConnection fc = null;
        try {
            if (dir == null) {
                e = FileSystemRegistry.listRoots();
            } else {
                fc = (FileConnection) Connector.open(dir, Connector.READ);
                e = fc.list();
            }
            while (e.hasMoreElements()) {
                String s = (String) e.nextElement();
                String low = s.toLowerCase();
                if (s.endsWith("/") || low.endsWith(".jpg") || low.endsWith(".jpeg") || low.endsWith(".png")) {
                    out.addElement(s);
                }
            }
        } finally {
            if (fc != null) fc.close();
        }
        return out;
    }

    public InputStream open(String url, long[] size) throws IOException {
        final FileConnection fc = (FileConnection) Connector.open(url, Connector.READ);
        final InputStream in;
        try {
            if (size != null) size[0] = fc.fileSize();     // from the same connection: one file access
            in = fc.openInputStream();
        } catch (IOException e) {
            fc.close();
            throw e;
        }
        return new InputStream() {              // closing the stream closes the file too
            public int read() throws IOException {
                return in.read();
            }

            public int read(byte[] b, int off, int len) throws IOException {
                return in.read(b, off, len);
            }

            public long skip(long n) throws IOException {
                return in.skip(n);
            }

            public void close() throws IOException {
                try {
                    in.close();
                } finally {
                    fc.close();
                }
            }
        };
    }

    /**
     * Where photos may be, by name: the phone's photo folder, the memory card's, the memory card,
     * then every drive. Each item is {label, folder url}.
     */
    public Vector places() {
        Vector out = new Vector();
        add(out, "Phone photos", System.getProperty("fileconn.dir.photos"));
        add(out, "Memory card photos", System.getProperty("fileconn.dir.memorycard.photos"));
        add(out, "Memory card", System.getProperty("fileconn.dir.memorycard"));
        Enumeration e = FileSystemRegistry.listRoots();
        while (e.hasMoreElements()) {
            String root = (String) e.nextElement();
            add(out, "Drive " + root, "file:///" + root);
        }
        return out;
    }

    private static void add(Vector out, String label, String url) {
        if (url == null || !url.endsWith("/")) return;
        for (int i = 0; i < out.size(); i++) if (((String[]) out.elementAt(i))[1].equals(url)) return;
        out.addElement(new String[] {label, url});
    }
}
