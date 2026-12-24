"""From an outline to a soft cut-out: alpha, the hand's own colour, and the shadow it casts.

Every pixel near the hand is a mix  I = a F + (1 - a) s B  of hand colour F, background B and shadow s. B is known: the
clean plate, or the card's own colour where the fingers lie over it. Chroma is linear in that mix and does not change
when a shadow darkens a neutral table, so `a` can be read from chroma alone.
"""
import cv2
import numpy as np

from .outline import gray, guided


def chroma(im: np.ndarray) -> np.ndarray:
    f = im.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return np.dstack([0.5 * r - 0.4187 * g - 0.0813 * b, -0.1687 * r - 0.3313 * g + 0.5 * b])


def luma(im: np.ndarray) -> np.ndarray:
    return 0.299 * im[..., 2] + 0.587 * im[..., 1] + 0.114 * im[..., 0]


def carry_out(img: np.ndarray, m: np.ndarray, sigmas=(3, 9, 27), default=None) -> np.ndarray:
    """img's values inside m carried outward. The narrowest masked blur that has support is used."""
    out, have = np.zeros_like(img, np.float32), np.zeros(m.shape, bool)
    if default is not None:
        out[:] = default
    mf = m.astype(np.float32)
    wide = (lambda x: x[..., None]) if img.ndim == 3 else (lambda x: x)
    for s in sigmas:
        w = cv2.GaussianBlur(mf, (0, 0), s)
        v = cv2.GaussianBlur(img.astype(np.float32) * wide(mf), (0, 0), s) / wide(np.maximum(w, 1e-4))
        take = ~have & (w > 0.02)
        out[take], have = v[take], have | take
    return out


def depth(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def matte(frame, plate, card, outline, reach, skin, soft=None):
    """Returns (alpha 0..1, hand colour BGR, shadow factor 0..1).

    outline  bool mask of the hand
    reach    how far (px) motion blur may spread past the outline
    skin     the hand's typical colour, for places too far from solid skin
    soft     SAM 2's edge-snapped probability; None selects the older colour-only path
    """
    f, from_sam = frame.astype(np.float32), soft is not None

    # Background: the plate at this frame's exposure, and under the fingers on the card, the card's colour.
    far = (cv2.dilate(outline.astype(np.uint8), np.ones((61, 61), np.uint8)) == 0) & ~card
    B = plate.astype(np.float32)
    if far.sum() > 5000:
        B = B * np.clip(np.median(f[far] / np.maximum(B[far], 8), axis=0), 0.85, 1.15)
    under = card & (cv2.dilate(outline.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    B = np.where(card[..., None], cv2.inpaint(frame, under.astype(np.uint8), 9, cv2.INPAINT_TELEA), B)

    inside, d = depth(outline), depth(~outline)
    sure = inside > 3.5
    F = carry_out(f, sure, default=skin)

    # Alpha from chroma: project the pixel's offset from the background onto the hand's offset.
    cB = chroma(B)
    dF = chroma(F) - cB
    den = (dF ** 2).sum(2)
    dI = cv2.GaussianBlur(chroma(f) - cB, (0, 0), 1.0)
    read = np.clip((dI * dF).sum(2) / np.maximum(den, 1.0), 0, 1).astype(np.float32)
    read[den < 40] = outline[den < 40]       # hand and ground share a chroma: fall back to the outline
    a = np.clip(guided(gray(frame), read, 3, 1e-3), 0, 1)
    t = np.clip((a - 0.2) / 0.4, 0, 1)       # solid edges stay solid; only motion blur stays in between
    a = t * t * (3 - 2 * t)
    free = a.copy()
    a = a * np.clip(1 - (d - reach) / max(3.0, 1.5 * reach), 0, 1)

    if from_sam:
        # On the table, where SAM 2 is unsure, chroma decides how far the hand goes: skin on white is its best case.
        a = np.where((soft > 0.1) & (d > 0) & ~card, free, a)
        # Over the card chroma is wrong both ways (a fingertip lit blue reads see-through, the card in the thumb's
        # shadow reads part skin), so SAM 2's edge is the alpha there, blended across the card's rim.
        w = cv2.GaussianBlur(card.astype(np.float32), (0, 0), 4)
        a = w * np.clip((soft - 0.3) / 0.4, 0, 1) + (1 - w) * a
        if reach > 6:
            a = cv2.GaussianBlur(a, (0, 0), reach / 4)
    else:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blue = (hsv[..., 0] > 88) & (hsv[..., 0] < 112) & (hsv[..., 1] > 90)
        solid = (d <= 2) & card & (cv2.dilate(blue.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        a = np.where(solid, np.maximum(a, cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.8)), a)
    alpha = np.where(sure, 1.0, a).astype(np.float32)

    # Shadow: read only where it is surely table, then carried in under the hand. Read at the hand's edge, the finger's
    # own darker rim was taken for a shadow and drew a halo.
    table = (alpha < 0.01) & (d > 3) & ~card
    s = np.clip(luma(f) / (luma(B) + 1), 0.3, 1.0)
    s = np.where(table, s, carry_out(s, table, (4, 12, 36), default=1.0))
    s = cv2.GaussianBlur(s, (0, 0), max(2.0, reach / 3) if from_sam else 2.0)

    if from_sam:
        # A pixel that is plainly hand keeps its colour; a mixed one takes the hand's colour from further in.
        plain = np.where(card, soft > 0.85, read >= 0.85)
        colour = np.where(plain[..., None], f, F)
        if reach > 6:
            deep = inside > min(10.0, reach)     # on a fast hand the outer px are motion smear, still part table
            if deep.sum() > 2000:
                colour = np.where(deep[..., None], colour, carry_out(f, deep, default=skin))
                sure = deep
    else:
        unmixed = (f - ((1 - alpha) * s)[..., None] * B) / np.maximum(alpha, 0.05)[..., None]
        w = np.clip((alpha - 0.55) / 0.35, 0, 1)[..., None]
        colour = np.clip(F * (1 - w) + unmixed * w, 0, 255)
    colour = np.where(sure[..., None], f, colour)
    colour[..., 0] = np.minimum(colour[..., 0], colour[..., 1] + 2)   # skin never has more blue than green
    return alpha, colour, s
