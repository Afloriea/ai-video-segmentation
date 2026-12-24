"""Three ways to get the hand's outline: hand-written colour rules, GrabCut, and SAM 2 with clean-up."""
from functools import lru_cache

import cv2
import numpy as np

from .clip import Clip


def gray(im: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.): smooths p so that its edges follow the edges of I."""
    def box(x):
        return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    return box(a) * I + box(mp - a * mI)


def colour_rules(frame: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """The first approach: skin colour that is not in the clean plate, plus rules for holes. Returns a bool mask."""
    f, pl = frame.astype(np.int16), plate.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    # Measured on this footage, (r-b)/r is 0.33-0.47 on skin, ~0.15 on the table in the hand's warm shadow, ~0.06 on
    # the bare table.
    sat = (r - b) / np.maximum(r, 1)
    skin = (sat > 0.2) & (r > 70) & (r >= g)
    pb, pr = pl[..., 0], pl[..., 2]
    skin_in_plate = cv2.dilate(((pr - pb > 16) & (pr > 70)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    m = ((np.abs(f - pl).max(2) > 20) & skin & ~skin_in_plate).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    size = st[:, cv2.CC_STAT_AREA].copy()
    size[0] = 0                                                      # label 0 is the background
    keep = (size >= max(3000, 0.35 * size.max()))[lab]

    # Fill specks, and larger holes only when pinkish (a nail, a highlight). A gap between fingers should stay open.
    n, lab, st, _ = cv2.connectedComponentsWithStats((~keep).astype(np.uint8))
    fill = np.zeros(n, bool)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if x == 0 or y == 0 or x + w == keep.shape[1] or y + h == keep.shape[0]:
            continue
        box = np.s_[y:y + h, x:x + w]
        fill[k] = area < 400 or (area < 6000 and float(np.median(sat[box][lab[box] == k])) > 0.09)
    return keep | fill[lab]


def grabcut(frame: np.ndarray, seed: np.ndarray, scale: float = 0.5, iterations: int = 4) -> np.ndarray:
    """OpenCV GrabCut, seeded with a rough mask: its inside is hand, far outside is background, the band is open."""
    size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    s = cv2.resize(seed.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    near = cv2.dilate(s, np.ones((41, 41), np.uint8)) > 0
    sure = cv2.erode(s, np.ones((15, 15), np.uint8)) > 0
    if not sure.any():
        return seed.copy()
    m = np.full(s.shape, cv2.GC_BGD, np.uint8)
    m[near] = cv2.GC_PR_BGD
    m[s > 0] = cv2.GC_PR_FGD
    m[sure] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), iterations, cv2.GC_INIT_WITH_MASK)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.float32)
    return cv2.resize(fg, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5


class Outlines:
    """Per-frame hand outlines for one clip. method: 'sam' (final), 'sam_raw', 'colour' or 'grabcut'."""

    def __init__(self, clip: Clip, method: str = "sam"):
        self.clip, self.method = clip, method

    @lru_cache(maxsize=16)
    def soft(self, i: int) -> np.ndarray:
        """SAM 2's probability moved onto the picture's own edges.

        SAM 2 predicts on a 256 px grid. Where it is unsure, its upsampled outline zig-zags a few px inside the true
        edge. A guided filter snaps it to the frame's edges: the shape stays SAM 2's, only the outline moves.
        """
        i = max(1, self.clip.clamp(i))   # frame 0 was made from clicks alone, with no memory, and is torn
        return np.clip(guided(gray(self.clip.frames[i]), self.clip.sam_probability(i), 6, 1e-3), 0, 1)

    @lru_cache(maxsize=16)
    def mask(self, i: int) -> np.ndarray:
        i = self.clip.clamp(i)
        if self.method == "colour":
            return colour_rules(self.clip.frames[i], self.clip.plate)
        if self.method == "grabcut":
            return grabcut(self.clip.frames[i], colour_rules(self.clip.frames[i], self.clip.plate))
        if self.method == "sam_raw":
            return self.clip.sam_probability(i) > 0.5

        m = self.soft(i) > 0.5
        # The hand is one piece: drop specks off it, and fill pinholes under 64 px (the thumb-index gap is ~1500 px).
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        size = st[:, cv2.CC_STAT_AREA].copy()
        size[0] = 0
        m = (size >= 0.2 * max(1, size.max()))[lab]
        n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8))
        pinhole = st[:, cv2.CC_STAT_AREA] < 64
        pinhole[0] = False
        return m | pinhole[lab]

    def _step(self, i: int) -> float:
        before, after = self.mask(i - 1), self.mask(i + 1)
        contours, _ = cv2.findContours(self.mask(i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        length = sum(cv2.arcLength(c, True) for c in contours) + 1
        return float(np.clip(2 + 1.5 * (before ^ after).sum() / (2 * length), 2, 20))

    def reach(self, i: int) -> float:
        """How far (px) motion blur may spread past the outline at frame i, from how fast the outline moves.

        A median over five frames: a one-frame flicker otherwise reads as a fast hand and blurs a still edge.
        """
        if self.method != "sam":
            return self._step(i)
        return float(np.median([self._step(j) for j in range(i - 2, i + 3)]))
