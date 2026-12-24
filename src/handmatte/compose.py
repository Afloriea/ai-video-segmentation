"""Put the cut-out hand, the photo it holds and both shadows over the new background."""
from functools import lru_cache

import cv2
import numpy as np

from .clip import SIZE, Clip, similarity
from .matting import depth, matte
from .outline import Outlines


def retouch(colour: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Even out the skin: edge-keeping smoothing, less redness, lifted shadows. Shape, nails and light stay."""
    im, f = colour.astype(np.uint8), colour.astype(np.uint8).astype(np.float32)
    smooth = cv2.bilateralFilter(cv2.bilateralFilter(im, 9, 28, 7), 9, 22, 5).astype(np.float32)
    out = f + (smooth - f) * 0.65 + (f - cv2.GaussianBlur(f, (0, 0), 1.2)) * 0.25
    lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    hand = alpha > 0.5
    if hand.any():
        mean = float(lab[..., 1][hand].mean())
        lab[..., 1] = mean + (lab[..., 1] - mean) * 0.55 - 1.5
        lab[..., 2] += 2.5
        lab[..., 0] = 255 * np.power(lab[..., 0] / 255, 0.88) * 0.96 + 6
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    return np.where(alpha[..., None] > 0, out, f)


class Compositor:
    def __init__(self, clip: Clip, method: str = "sam"):
        self.clip, self.outlines = clip, Outlines(clip, method)
        self.from_sam = method == "sam"
        self.background = cv2.imread(str(clip.data / "background.png")).astype(np.float32)
        self.photo = cv2.imread(str(clip.data / "photo.jpg"))
        # the photo's width in the hand (first frame) and in the stamp (last): its height above the page between them
        self.width_held, self.width_placed = clip.photo_pose(0)[3], clip.photo_pose(len(clip) - 1)[3]

    @lru_cache(maxsize=16)
    def skin(self, i: int) -> np.ndarray:
        """Median hand colour of the latest frame, up to i, that shows enough solid hand."""
        for j in range(i, -1, -1):
            sure = depth(self.outlines.mask(j)) > 3.5
            if sure.sum() > 20000:
                return np.median(self.clip.frames[j].astype(np.float32)[sure], axis=0)
        return np.array([118, 140, 190], np.float32)

    def cut_out(self, i: int):
        """(alpha, hand colour, shadow) at frame i, carried on past the footage's edges."""
        clip, frame = self.clip, self.clip.frames[i]
        alpha, colour, shadow = matte(frame, clip.plate, clip.card(i), self.outlines.mask(i), self.outlines.reach(i),
                                      self.skin(i), self.outlines.soft(i) if self.from_sam else None)
        if clip.outside.any():
            out = clip.outside
            alpha, colour, shadow = clip.extend(alpha, odd=True), clip.extend(colour), clip.extend(shadow)
            # only the forearm is carried on; thin things such as fingertips are not
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
            alpha = np.where(out, cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel), alpha)
            fade = 0.55 + 0.45 * np.exp(-clip.beyond / 260)
            colour = np.where(out[..., None], cv2.GaussianBlur(colour, (0, 0), 3) * fade[..., None], colour)
        shadow = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 2.5)
        dark = np.maximum(0, (1 - shadow) - 0.05) / 0.95                 # under 5 % is exposure noise, not a shadow
        dark = dark * np.clip((len(clip) - 1 - i) / 8, 0, 1)             # gone by the last frame
        return alpha, np.clip(colour, 0, 255), 1 - dark

    def render(self, i: int, background: np.ndarray = None) -> np.ndarray:
        """The finished composite at frame i."""
        alpha, colour, shadow = self.cut_out(i)
        img = (self.background if background is None else background.astype(np.float32)) * shadow[..., None]

        pose = self.clip.photo_pose(i)
        h, w = self.photo.shape[:2]
        M = similarity((w / 2, h / 2, 0.0, w), pose)
        photo = cv2.warpAffine(self.photo, M, (SIZE, SIZE), flags=cv2.INTER_AREA).astype(np.float32)
        cover = cv2.warpAffine(np.ones((h, w), np.float32), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        # the photo is larger than the card, so its shadow is drawn: offset and softness follow its height
        height = float(np.clip((pose[3] - self.width_placed) / (self.width_held - self.width_placed), 0, 1.2))
        if height > 0.01:
            drop = np.roll(cover, (int(6 + 34 * height), int(3 + 10 * height)), (0, 1))
            drop = cv2.GaussianBlur(drop, (0, 0), 5 + 22 * height) * min(1.0, height * 3) * 0.55
            img = img * (1 - drop[..., None])
        img = img * (1 - cover[..., None]) + photo * cover[..., None]

        under, hand, a = img, retouch(colour, alpha), alpha[..., None]
        img = img * (1 - a) + hand * a
        # a trace of the scene's light on the hand's outline
        rim = np.clip(alpha - cv2.erode(alpha, np.ones((3, 3), np.uint8)), 0, 1) * 0.12
        img = img + (cv2.GaussianBlur(under, (0, 0), 3) - hand) * (rim * alpha)[..., None]
        return np.clip(img, 0, 255).astype(np.uint8)
