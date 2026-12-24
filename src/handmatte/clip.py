"""The working clip and everything measured from it: clean plate, card and photo poses, SAM 2 masks, geometry."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SIZE = 1080            # the square working crop, in px
CARD_RATIO = 9 / 5.4   # business card, long side / short side


def similarity(src, dst) -> np.ndarray:
    """2x3 matrix taking one pose (cx, cy, angle, width) onto another."""
    f, r = dst[3] / src[3], dst[2] - src[2]
    R = f * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    return np.hstack([R, (np.array(dst[:2]) - R @ np.array(src[:2]))[:, None]])


class Frames:
    """The video's frames by index, decoded on demand: a whole 1080 px clip in memory is ~0.85 GB per process."""

    def __init__(self, path: Path, keep: int = 24):
        self.path, self.keep, self.cache = str(path), keep, {}
        self._open()
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.count:
            raise FileNotFoundError(f"no frames in {path}")

    def _open(self):
        self.cap, self.at = cv2.VideoCapture(self.path), 0

    def __len__(self):
        return self.count

    def __getitem__(self, i: int) -> np.ndarray:
        if not 0 <= i < self.count:
            raise IndexError(i)
        if i not in self.cache:
            if i < self.at:
                self._open()
            while self.at < i:            # stepping, not seeking: seeking is not frame-exact in every codec
                self.cap.grab()
                self.at += 1
            ok, frame = self.cap.read()
            self.at += 1
            if not ok:
                raise IOError(f"cannot decode frame {i} of {self.path}")
            self.cache[i] = frame
            if len(self.cache) > self.keep:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]


class Clip:
    def __init__(self, data: Path = DATA):
        self.data = data
        self.frames = Frames(data / "clip.mp4")
        self.plate = cv2.imread(str(data / "plate.jpg"))
        self.track = json.loads((data / "track.json").read_text())
        self.fps = self.track["fps"]
        self.land = self.track["land_frame"]           # the photo lies in the stamp from here on
        self.still = tuple(self.track["still_frames"])  # the hand rests between these two frames
        self.M = np.array(self.track["footage_to_crop"])

        # The crop reaches past the footage on two sides. `beyond` is the distance to the nearest real pixel.
        w, h = self.track["footage_size"]
        inside = cv2.warpAffine(np.full((h, w), 255, np.uint8), self.M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        self.beyond = cv2.distanceTransform((inside < 128).astype(np.uint8), cv2.DIST_L2, 5)
        self.outside = self.beyond > 0

    def __len__(self):
        return len(self.frames)

    def clamp(self, i: int) -> int:
        return int(np.clip(i, 0, len(self) - 1))

    def card(self, i: int, grow: int = 15) -> np.ndarray:
        """The business card's area at frame i, from its tracked pose, grown a little."""
        cx, cy, ux, uy, short = self.track["card"][i]
        c, u, n = np.array([cx, cy]), np.array([ux, uy]), np.array([-uy, ux])
        a, b = u * CARD_RATIO * short / 2, n * short / 2
        m = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(m, np.array([c + a + b, c - a + b, c - a - b, c + a - b]).astype(np.int32), 255)
        return cv2.dilate(m, np.ones((grow, grow), np.uint8)) > 0

    def photo_pose(self, i: int) -> tuple:
        """Where the photo lies at frame i. Once placed it is locked to the average pose: tracking jitters by a pixel."""
        poses = np.array(self.track["photo"])
        rest = poses[self.land:].mean(0)
        if i >= self.land:
            return tuple(rest)
        k = np.clip((i - (self.land - 12)) / 12, 0, 1)
        return tuple(poses[i] * (1 - k) + rest * k)

    @lru_cache(maxsize=16)
    def sam_probability(self, i: int) -> np.ndarray:
        """SAM 2's raw per-pixel hand probability (0..1) at frame i."""
        p = cv2.imread(str(self.data / "sam_masks" / f"{i:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if p is None:
            raise FileNotFoundError(f"no SAM 2 mask for frame {i}; run scripts/run_sam2.py")
        return p.astype(np.float32) / 255

    def extend(self, img: np.ndarray, odd: bool = False) -> np.ndarray:
        """Refill the part of the crop that lies past the footage.

        Right edge: the border repeats, so the forearm runs on. Top and bottom: mirrored, because repeating them turned
        the curled fingers into straight bars. `odd` (used for alpha) mirrors about the edge's own value, which carries
        an outline on along its slope instead of folding it back into a kink.
        """
        pad, (w, h) = 400, self.track["footage_size"]
        f = cv2.warpAffine(img, cv2.invertAffineTransform(self.M), (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        if odd:
            f = f.astype(np.float32)
            edge = cv2.copyMakeBorder(f, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
            f = np.clip(2 * edge - cv2.copyMakeBorder(f, pad, pad, 0, 0, cv2.BORDER_REFLECT_101), 0, 1)
        else:
            f = cv2.copyMakeBorder(f, pad, pad, 0, 0, cv2.BORDER_REFLECT)
        f = cv2.copyMakeBorder(f, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
        M = self.M.copy()
        M[:, 2] -= M[:, :2] @ np.array([pad, pad], float)
        back = cv2.warpAffine(f, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = self.outside[..., None] if img.ndim == 3 else self.outside
        return np.where(mask, back, img).astype(img.dtype)
