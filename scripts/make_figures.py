"""Regenerate every figure in docs/ from data/.

    python scripts/make_figures.py               # all of them (run render.py first)
    python scripts/make_figures.py comparison    # one
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handmatte.clip import Clip
from handmatte.compose import Compositor
from handmatte.matting import matte
from handmatte.outline import Outlines

DOCS = ROOT / "docs"
INK, MUTED = "#191919", "#666666"
GAP = 8


def grid(rows, columns, labels, path, tile, margin=112):
    """Tiles with a header over every column and a label left of every row."""
    left, top = (margin if any(labels) else 0), 40
    w = left + len(columns) * (tile + GAP) - GAP
    h = top + len(rows) * (tile + GAP) - GAP
    page = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(page)
    for c, name in enumerate(columns):
        draw.text((left + c * (tile + GAP) + tile / 2, top / 2), name, INK, ImageFont.load_default(17), anchor="mm")
    for r, (row, label) in enumerate(zip(rows, labels)):
        y = top + r * (tile + GAP)
        draw.multiline_text((0, y + tile / 2), label, MUTED, ImageFont.load_default(14), anchor="lm", spacing=5)
        for c, im in enumerate(row):
            im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            im = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA if im.shape[0] > tile else cv2.INTER_CUBIC)
            page.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (left + c * (tile + GAP), y))
    page.save(DOCS / path, quality=90)


def window(clip, i, size, dx=-0.3, dy=-0.45):
    """A square crop placed by the thumb tip: the leftmost point of the hand."""
    ys, xs = np.nonzero(Outlines(clip).mask(i))
    k = xs.argmin()
    x = int(np.clip(xs[k] + dx * size, 0, 1080 - size))
    y = int(np.clip(ys[k] + dy * size, 0, 1080 - size))
    return lambda im: im[y:y + size, x:x + size]


def as_image(alpha):
    return (np.clip(alpha, 0, 1) * 255).astype(np.uint8)


def drawn(im, mask, colour, width=1):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(im.copy(), contours, -1, colour, width, cv2.LINE_AA)


def comparison():
    clip = Clip()
    old, new = Compositor(clip, "colour"), Compositor(clip, "sam")
    rows, labels = [], []
    for i, note in [(36, "held above\nthe page"), (84, "coming down"), (132, "nearly there"), (156, "sliding in"),
                    (204, "at rest"), (232, "leaving")]:
        crop = window(clip, i, 440)
        rows.append([crop(clip.frames[i]), crop(as_image(old.cut_out(i)[0])), crop(as_image(new.cut_out(i)[0])),
                     crop(old.render(i)), crop(new.render(i))])
        labels.append(f"frame {i}\n{note}")
    grid(rows, ["footage", "alpha: colour rules", "alpha: SAM 2 + fixes", "result: colour rules",
                "result: SAM 2 + fixes"], labels, "comparison.jpg", 260)


def outlines():
    clip = Clip()
    methods = ["colour", "grabcut", "sam_raw", "sam"]
    rows, labels = [], []
    for i, note in [(20, "held"), (84, "coming down"), (156, "sliding in"), (232, "leaving")]:
        crop = window(clip, i, 360)
        rows.append([crop(drawn(clip.frames[i], Outlines(clip, m).mask(i), (40, 40, 235), 2)) for m in methods])
        labels.append(f"frame {i}\n{note}")
    grid(rows, ["colour rules", "GrabCut", "SAM 2, raw", "SAM 2 + clean-up"], labels, "outlines.jpg", 320)


def layers():
    clip, i = Clip(), 110
    comp = Compositor(clip)
    alpha, colour, shadow = comp.cut_out(i)
    hand = colour * alpha[..., None] + 205 * (1 - alpha[..., None])
    grid([[drawn(clip.frames[i], comp.outlines.mask(i), (40, 40, 235), 4), as_image(alpha), hand.astype(np.uint8),
           as_image(shadow), comp.render(i)]],
         ["1  outline", "2  alpha", "3  hand colour", "4  shadow", "5  composite"], [""], "layers.jpg", 300)


def fixes():
    """Three of the problems found by looking at every frame, each before and after."""
    clip = Clip()
    raw, comp = Outlines(clip, "sam_raw"), Compositor(clip)
    checker = np.where((np.indices((1080, 1080)) // 20).sum(0)[..., None] % 2, 190, 225).astype(np.float32)

    def cut(i, a, colour=None):
        colour = clip.frames[i] if colour is None else colour
        return (colour * a[..., None] + checker * (1 - a[..., None])).astype(np.uint8)

    first = window(clip, 1, 420, dx=-0.1, dy=-0.5)
    edge = lambda im: im[782:852, 738:808]
    tail = lambda im: im[780:1080, 780:1080]
    alpha, colour, _ = comp.cut_out(40)
    # without the refill, the crop past the footage is just the last row and column of pixels repeated
    repeated = matte(clip.frames[40], clip.plate, clip.card(40), comp.outlines.mask(40), comp.outlines.reach(40),
                     comp.skin(40), comp.outlines.soft(40))[0]
    pairs = [
        ("SAM 2's first frame:\nno click on the\nindex finger", first(cut(0, raw.mask(0).astype(np.float32))),
         first(cut(0, comp.outlines.mask(0).astype(np.float32)))),
        ("256 px grid:\noutline cuts\ncorners", edge(drawn(clip.frames[24], raw.mask(24), (40, 40, 235))),
         edge(drawn(clip.frames[24], comp.outlines.mask(24), (40, 40, 235)))),
        ("past the footage:\nfingers run on\nas bars", tail(cut(40, repeated)), tail(cut(40, alpha, colour))),
    ]
    grid([[a, b] for _, a, b in pairs], ["before", "after"], [n for n, _, _ in pairs], "fixes.jpg", 340, margin=160)


def demo():
    """Footage and result side by side, 15 fps. Uses the frames written by render.py."""
    clip, done = Clip(), ROOT / "output" / "frames_sam"
    if not (done / f"{len(clip) - 1:04d}.png").exists():
        sys.exit("run scripts/render.py first")
    with tempfile.TemporaryDirectory() as tmp:
        for k, i in enumerate(range(0, len(clip), 4)):
            left, right = [cv2.resize(im, (400, 400), interpolation=cv2.INTER_AREA)
                           for im in (clip.frames[i], cv2.imread(str(done / f"{i:04d}.png")))]
            cv2.imwrite(f"{tmp}/{k:04d}.png", np.hstack([left, np.full((400, 8, 3), 255, np.uint8), right]))
        filters = ("tpad=stop_mode=clone:stop_duration=0.8,split[a][b];[a]palettegen=max_colors=160[p];"
                   "[b][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", "15", "-i",
                        f"{tmp}/%04d.png", "-vf", filters, str(DOCS / "demo.gif")], check=True)


FIGURES = {f.__name__: f for f in (comparison, outlines, layers, fixes, demo)}

if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
        print("docs/" + name)
