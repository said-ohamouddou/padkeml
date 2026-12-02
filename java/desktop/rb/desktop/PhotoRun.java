package rb.desktop;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import rb.Jpeg;
import rb.Photo;

/**
 * The phone's photo code on a desktop JVM, so tests can compare it with retrobench.prepare_photo.
 *   PhotoRun prepare in.bin out.bin   in: int srcW, srcH, c, h, w; float mean[c], std[c]; int argb[srcW*srcH]
 *                                     out: float input[c*h*w]  (all big-endian)
 *   PhotoRun size picture.jpg         prints "w h", or "none"
 *   PhotoRun jpeg photo.jpg scale out decodes with rb.Jpeg at 1/scale; out: int w, h, then w*h RGB bytes
 *   PhotoRun info photo.jpg         the decoder's header pass: prints "w h <thumbnail bytes|none> <ok|problem>"
 *   PhotoRun exif photo.jpg out       one header pass: prints "w h <thumbnail bytes|none>", writes the thumbnail to out
 */
public final class PhotoRun {

    public static void main(String[] args) throws Exception {
        if (args.length == 3 && args[0].equals("prepare")) {
            DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])));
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
            DataOutputStream o = new DataOutputStream(new FileOutputStream(args[2]));
            for (int i = 0; i < out.length; i++) o.writeFloat(out[i]);
            o.close();
        } else if (args.length == 2 && args[0].equals("size")) {
            FileInputStream f = new FileInputStream(args[1]);
            int[] s = Photo.size(f);
            f.close();
            System.out.println(s == null ? "none" : s[0] + " " + s[1]);
        } else if (args.length == 4 && args[0].equals("jpeg")) {
            FileInputStream f = new FileInputStream(args[1]);
            Jpeg j;
            try {
                j = new Jpeg(new BufferedInputStream(f), Integer.parseInt(args[2]));
            } catch (java.io.IOException e) {
                System.out.println("refused: " + e.getMessage());
                f.close();
                return;
            }
            DataOutputStream o = new DataOutputStream(new java.io.BufferedOutputStream(new FileOutputStream(args[3])));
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
            f.close();
            System.out.println(j.fullWidth + " " + j.fullHeight);
        } else if (args.length == 2 && args[0].equals("info")) {
            FileInputStream f = new FileInputStream(args[1]);
            Jpeg j = new Jpeg(new BufferedInputStream(f));
            f.close();
            System.out.println(j.fullWidth + " " + j.fullHeight + " " + (j.thumbnail == null ? "none" : String.valueOf(j.thumbnail.length))
                    + " " + (j.problem == null ? "ok" : j.problem));
        } else if (args.length == 3 && args[0].equals("exif")) {
            FileInputStream f = new FileInputStream(args[1]);
            int[] size = new int[2];
            byte[] t = Jpeg.header(new BufferedInputStream(f), size);
            f.close();
            System.out.println(size[0] + " " + size[1] + (t == null ? " none" : " " + t.length));
            if (t != null) {
                FileOutputStream o = new FileOutputStream(args[2]);
                o.write(t);
                o.close();
            }
        } else {
            System.err.println("usage: PhotoRun prepare <in> <out> | size <picture> | jpeg <photo> <scale> <out> | exif <photo> <out>");
            System.exit(2);
        }
    }
}
