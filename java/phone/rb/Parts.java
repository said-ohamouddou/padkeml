package rb;

import java.io.IOException;
import java.io.InputStream;

/**
 * Reads a data file that the jar stores as small parts (name.0, name.1, ...) as one stream.
 * Some phones (a Nokia 6600i, for one) hold an opened jar file whole in the Java heap, so a model
 * stored as one file would need twice its size while loading. Here only one part is open at a
 * time: each is opened when it is needed and closed before the next.
 */
public final class Parts extends InputStream {

    private final Class owner;
    private final String name;
    private final int count;
    private int next;
    private InputStream part;

    /** owner: a class from the same jar. name: e.g. "/model.bin". */
    public Parts(Class owner, String name, int count) {
        this.owner = owner;
        this.name = name;
        this.count = count;
    }

    /** Opens the next part; false at the end of the data. */
    private boolean advance() throws IOException {
        close();
        if (next >= count) return false;
        String path = name + "." + next;
        part = owner.getResourceAsStream(path);
        if (part == null) throw new IOException("missing " + path + " in the jar");
        next++;
        return true;
    }

    public int read() throws IOException {
        while (true) {
            if (part != null) {
                int b = part.read();
                if (b >= 0) return b;
            }
            if (!advance()) return -1;
        }
    }

    public int read(byte[] b, int off, int len) throws IOException {
        if (len == 0) return 0;
        while (true) {
            if (part != null) {
                int n = part.read(b, off, len);
                if (n > 0) return n;
            }
            if (!advance()) return -1;
        }
    }

    public void close() throws IOException {
        InputStream p = part;
        part = null;                // lets the phone free this part
        if (p != null) p.close();
    }
}
