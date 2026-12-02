package kp;

import javax.microedition.lcdui.Canvas;
import javax.microedition.media.Manager;
import javax.microedition.media.Player;
import javax.microedition.media.control.VideoControl;

/**
 * The camera (JSR-135, MMAPI) for "Try it". Loaded by name only when the camera is used, so phones
 * without MMAPI still install and run the benchmark. Synchronized: the screen's Back key may close
 * the camera while a worker thread opens it or takes a snapshot.
 */
public final class Camera implements TryIt.Snapper {

    private Player player;
    private VideoControl video;

    public Camera() { }

    public synchronized void open(String locator, Canvas view) throws Exception {
        close();
        try {
            player = Manager.createPlayer(locator);
            player.realize();
            video = (VideoControl) player.getControl("VideoControl");
            if (video == null) throw new Exception("no VideoControl");
            video.initDisplayMode(VideoControl.USE_DIRECT_VIDEO, view);
            try {
                video.setDisplayLocation(0, 0);
                video.setDisplaySize(view.getWidth(), view.getHeight());
            } catch (Exception e) {
                // the phone keeps its own viewfinder size
            }
            video.setVisible(true);
            player.start();
        } catch (Exception e) {
            close();
            throw e;
        }
    }

    public synchronized byte[] snap(String type) throws Exception {
        if (video == null) throw new Exception("camera not open");
        return video.getSnapshot(type);
    }

    public synchronized void close() {
        if (player != null) {
            try {
                player.close();
            } catch (Throwable e) {
                // closing anyway
            }
        }
        player = null;
        video = null;
    }
}
