package rb.desktop;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import rb.Jpeg;
import rb.Photo;

/**
 * The phone's photo code on a desktop JVM, so the tests can compare it with retrobench.prepare_photo
 * and with libjpeg (all numbers big-endian):
 * <pre>
 *   PhotoRun prepare in.bin out.bin        in: int srcW, srcH, c, h, w; float mean[c], std[c]; int argb[srcW*srcH]
 *                                          out: float input[c*h*w]
 *   PhotoRun size picture                  prints "w h" (JPEG or PNG header), or "none"
 *   PhotoRun info photo.jpg [thumb.jpg]    the decoder's header pass: prints "w h thumbnail-bytes|none ok|problem",
 *                                          and writes the EXIF thumbnail to thumb.jpg if there is one
 *   PhotoRun jpeg photo.jpg scale out.bin  decodes at 1/scale; out: int w, h, then w*h RGB bytes;
 *                                          prints "refused: reason" for a file the decoder cannot read
 * </pre>
 */
public final class PhotoRun {

    public static void main(String[] args) throws Exception {
        if (args.length == 3 && args[0].equals("prepare")) {
            prepare(args[1], args[2]);
        } else if (args.length == 2 && args[0].equals("size")) {
            FileInputStream f = new FileInputStream(args[1]);
            int[] s = Photo.size(f);
            f.close();
            System.out.println(s == null ? "none" : s[0] + " " + s[1]);
        } else if ((args.length == 2 || args.length == 3) && args[0].equals("info")) {
            info(args[1], args.length == 3 ? args[2] : null);
        } else if (args.length == 4 && args[0].equals("jpeg")) {
            decode(args[1], Integer.parseInt(args[2]), args[3]);
        } else {
            System.err.println("usage: PhotoRun prepare <in> <out> | size <picture> | info <photo> [<thumbnail>]"
                    + " | jpeg <photo> <scale> <out>");
            System.exit(2);
        }
    }

    private static void prepare(String inPath, String outPath) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(inPath)));
        final int srcW = in.readInt(), srcH = in.readInt();
        int c = in.readInt(), h = in.readInt(), w = in.readInt();
        float[] mean = new float[c], std = new float[c];
        for (int k = 0; k < c; k++) mean[k] = in.readFloat();
        for (int k = 0; k < c; k++) std[k] = in.readFloat();
        final int[] pixels = new int[srcW * srcH];
        for (int i = 0; i < pixels.length; i++) pixels[i] = in.readInt();
        in.close();
        float[] out = new float[c * h * w];
        Photo.prepare(new Photo.Rows() {
            public void row(int y, int[] argb) {
                System.arraycopy(pixels, y * srcW, argb, 0, srcW);
            }
        }, srcW, srcH, c, h, w, mean, std, out);
        DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(outPath)));
        for (int i = 0; i < out.length; i++) o.writeFloat(out[i]);
        o.close();
    }

    private static void info(String photo, String thumbPath) throws IOException {
        FileInputStream f = new FileInputStream(photo);
        Jpeg j = new Jpeg(new BufferedInputStream(f));
        f.close();
        System.out.println(j.fullWidth + " " + j.fullHeight + " "
                + (j.thumbnail == null ? "none" : String.valueOf(j.thumbnail.length)) + " "
                + (j.problem == null ? "ok" : j.problem));
        if (thumbPath != null && j.thumbnail != null) {
            FileOutputStream o = new FileOutputStream(thumbPath);
            o.write(j.thumbnail);
            o.close();
        }
    }

    private static void decode(String photo, int scale, String outPath) throws IOException {
        FileInputStream f = new FileInputStream(photo);
        try {
            Jpeg j;
            try {
                j = new Jpeg(new BufferedInputStream(f), scale);
            } catch (IOException e) {
                System.out.println("refused: " + e.getMessage());
                return;
            }
            DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(outPath)));
            o.writeInt(j.width);
            o.writeInt(j.height);
            int[] row = new int[j.width];
            for (int y = 0; y < j.height; y++) {
                j.row(y, row);
                for (int x = 0; x < j.width; x++) {
                    o.writeByte(row[x] >> 16);
                    o.writeByte(row[x] >> 8);
                    o.writeByte(row[x]);
                }
            }
            o.close();
            System.out.println(j.fullWidth + " " + j.fullHeight);
        } finally {
            f.close();
        }
    }
}
