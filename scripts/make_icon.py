"""Developer script: draws the retrobench logo as pixel art.

    python scripts/make_icon.py

Writes the phone icon (46 x 46, the size Series 40 phones like the Nokia 6600i show) into the
package, and a large copy for the README. The logo: an old candy-bar phone whose green LCD shows a
rising benchmark bar chart. Needs Pillow.
"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ICON = ROOT / "src" / "retrobench" / "_runtime" / "icon.png"
LOGO = ROOT / "docs" / "logo.png"

SIZE = 46
CLEAR = (0, 0, 0, 0)
OUTLINE = (12, 18, 26, 255)
BODY = (38, 52, 68, 255)
BODY_LIGHT = (70, 92, 116, 255)       # left/top edge highlight
BODY_DARK = (26, 36, 48, 255)         # right/bottom edge shade
LCD = (166, 196, 106, 255)            # classic green monochrome screen
LCD_DARK = (128, 156, 76, 255)        # screen border / grid line
INK = (34, 52, 20, 255)               # LCD "pixels"
ACCENT = (255, 204, 0, 255)           # the best bar
KEY = (120, 140, 160, 255)
KEY_DARK = (84, 100, 118, 255)
GREEN_KEY = (51, 204, 102, 255)


def rect(d, x0, y0, x1, y1, c):
    d.rectangle([x0, y0, x1, y1], fill=c)


def draw() -> Image.Image:
    im = Image.new("RGBA", (SIZE, SIZE), CLEAR)
    d = ImageDraw.Draw(im)

    # antenna stub (top right)
    rect(d, 29, 1, 33, 6, OUTLINE)
    rect(d, 30, 2, 32, 6, BODY_LIGHT)

    # body: x 8..37, y 5..44, corners cut for a rounded look
    x0, y0, x1, y1 = 8, 5, 37, 44
    rect(d, x0 + 2, y0, x1 - 2, y1, OUTLINE)
    rect(d, x0, y0 + 2, x1, y1 - 2, OUTLINE)
    rect(d, x0 + 1, y0 + 1, x1 - 1, y1 - 1, OUTLINE)
    rect(d, x0 + 2, y0 + 1, x1 - 2, y1 - 1, BODY)
    rect(d, x0 + 1, y0 + 2, x1 - 1, y1 - 2, BODY)
    rect(d, x0 + 2, y0 + 1, x1 - 3, y0 + 1, BODY_LIGHT)          # top highlight
    rect(d, x0 + 1, y0 + 2, x0 + 1, y1 - 3, BODY_LIGHT)          # left highlight
    rect(d, x0 + 3, y1 - 1, x1 - 2, y1 - 1, BODY_DARK)           # bottom shade
    rect(d, x1 - 1, y0 + 3, x1 - 1, y1 - 2, BODY_DARK)           # right shade

    # earpiece slot
    rect(d, 19, 8, 26, 8, OUTLINE)

    # LCD: x 12..33, y 11..29
    sx0, sy0, sx1, sy1 = 12, 11, 33, 29
    rect(d, sx0, sy0, sx1, sy1, OUTLINE)
    rect(d, sx0 + 1, sy0 + 1, sx1 - 1, sy1 - 1, LCD_DARK)
    rect(d, sx0 + 2, sy0 + 2, sx1 - 2, sy1 - 2, LCD)

    # bar chart on the LCD: baseline + four rising bars, the last one highlighted
    base = sy1 - 3
    rect(d, sx0 + 3, base, sx1 - 3, base, INK)
    bars = [(15, 4), (19, 7), (23, 10), (27, 13)]                 # (x, height)
    for i, (bx, bh) in enumerate(bars):
        colour = ACCENT if i == len(bars) - 1 else INK
        rect(d, bx, base - bh, bx + 2, base - 1, colour)
        if colour == ACCENT:                                      # dark outline so yellow reads on green
            rect(d, bx - 1, base - bh - 1, bx + 3, base - bh - 1, INK)
            rect(d, bx - 1, base - bh, bx - 1, base - 1, INK)
            rect(d, bx + 3, base - bh, bx + 3, base - 1, INK)
    # a little "signal" dot top-left of the screen, like an old status bar
    rect(d, sx0 + 3, sy0 + 3, sx0 + 4, sy0 + 3, INK)
    rect(d, sx0 + 3, sy0 + 5, sx0 + 6, sy0 + 5, INK)

    # soft keys and the green call key under the screen
    rect(d, 12, 32, 16, 33, KEY)
    rect(d, 29, 32, 33, 33, KEY)
    rect(d, 20, 32, 25, 34, KEY_DARK)
    rect(d, 21, 32, 24, 33, GREEN_KEY)

    # keypad: 3 x 3 keys
    for row in range(3):
        for col in range(3):
            kx, ky = 13 + col * 7, 36 + row * 2 + row
            rect(d, kx, ky, kx + 4, ky + 1, KEY)
            rect(d, kx, ky + 1, kx + 4, ky + 1, KEY_DARK)
    return im


def main():
    im = draw()
    ICON.parent.mkdir(parents=True, exist_ok=True)
    im.save(ICON, optimize=True)
    LOGO.parent.mkdir(parents=True, exist_ok=True)
    im.resize((SIZE * 4, SIZE * 4), Image.NEAREST).save(LOGO, optimize=True)
    print(f"wrote {ICON} ({ICON.stat().st_size} bytes) and {LOGO}")


if __name__ == "__main__":
    main()
