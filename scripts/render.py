"""Composite the clip -> output/composite.mp4.

    python scripts/render.py                     # the final version (SAM 2 outline)
    python scripts/render.py --method colour     # the colour-rule version, for comparison
"""
import argparse
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handmatte.clip import Clip
from handmatte.compose import Compositor

comp = None


def start(method):
    global comp
    cv2.setNumThreads(1)
    comp = Compositor(Clip(), method)


def work(job):
    i, path = job
    cv2.imwrite(path, comp.render(i))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["sam", "colour"], default="sam")
    ap.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() // 2)))
    args = ap.parse_args()
    frames = ROOT / "output" / f"frames_{args.method}"
    frames.mkdir(parents=True, exist_ok=True)
    clip = Clip()
    jobs = [(i, str(frames / f"{i:04d}.png")) for i in range(len(clip))]
    with Pool(args.workers, start, (args.method,)) as pool:
        pool.map(work, jobs, chunksize=max(1, len(jobs) // args.workers))
    out = ROOT / "output" / ("composite.mp4" if args.method == "sam" else f"composite_{args.method}.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(clip.fps),
                    "-i", str(frames / "%04d.png"), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out)], check=True)
    print(out.relative_to(ROOT))
