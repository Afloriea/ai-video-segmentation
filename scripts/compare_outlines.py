"""Compare the outlines of four methods without ground truth -> results/outlines.csv and a summary.

rest   For part of the clip the hand does not move, so any change between neighbouring frames is error. Reported as
       pixels that switched, divided by the outline's length. This is steadiness, not accuracy.
diff   How far each method is from the final outline (which was checked by eye on every frame), as a share of the
       hand's area. This is disagreement with the version that was accepted, not a score against a labelled truth.

    python scripts/compare_outlines.py
"""
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handmatte.clip import Clip
from handmatte.outline import Outlines, colour_rules, grabcut

METHODS = ["colour", "grabcut", "sam_raw", "sam"]


def masks_at(clip, final, i):
    """All four outlines at frame i, only where there is real footage. The colour rules also seed GrabCut."""
    colour = colour_rules(clip.frames[i], clip.plate)
    found = {"colour": colour, "grabcut": grabcut(clip.frames[i], colour), "sam_raw": clip.sam_probability(i) > 0.5,
             "sam": final.mask(i)}
    return {name: m & ~clip.outside for name, m in found.items()}


def run(job):
    first, last = job
    cv2.setNumThreads(1)
    clip = Clip()
    final = Outlines(clip, "sam")
    kernel = np.ones((3, 3), np.uint8)
    rows, prev = [], masks_at(clip, final, first - 1) if first else None
    for i in range(first, last):
        now = masks_at(clip, final, i)
        ref = now["sam"]
        for name, m in now.items():
            rows.append({"frame": i, "method": name, "area": int(m.sum()),
                         "outline": int((m & (cv2.erode(m.astype(np.uint8), kernel) == 0)).sum()),
                         "pieces": cv2.connectedComponents(m.astype(np.uint8))[0] - 1,
                         "missing": int((ref & ~m).sum()), "extra": int((m & ~ref).sum()),
                         "final_area": int(ref.sum()),
                         "switched": "" if prev is None else int((m ^ prev[name]).sum())})
        prev = now
    return rows


if __name__ == "__main__":
    clip, step = Clip(), 21
    jobs = [(i, min(i + step, len(clip))) for i in range(0, len(clip), step)]
    with Pool(max(1, min(6, os.cpu_count() - 2))) as pool:
        table = [r for rows in pool.map(run, jobs, chunksize=1) for r in rows]
    out = ROOT / "results" / "outlines.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, table[0].keys())
        w.writeheader()
        w.writerows(table)
    a, b = clip.still
    print(f"rest: frames {a}-{b}; diff: all {len(clip)} frames")
    print(f"{'method':9} {'rest mean px':>13} {'rest worst px':>14} {'diff mean':>10} {'diff median':>12} {'diff worst':>17} {'>5 %':>5}")
    for m in METHODS:
        rows = [r for r in table if r["method"] == m]
        rest = [r["switched"] / r["outline"] for r in rows if a < r["frame"] <= b]
        diff = [100 * (r["missing"] + r["extra"]) / max(1, r["final_area"]) for r in rows]
        k = int(np.argmax(diff))
        print(f"{m:9} {np.mean(rest):13.2f} {np.max(rest):14.2f} {np.mean(diff):9.1f}% {np.median(diff):11.1f}% "
              f"{diff[k]:8.1f}% (f{k:03}) {sum(d > 5 for d in diff):5}")
