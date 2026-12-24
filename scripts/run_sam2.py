"""Track the hand through the clip with the SAM 2.1 video predictor -> data/sam_masks/<frame>.png (probability 0..255).

The masks are already in the repo; run this only to regenerate them. Needs PyTorch and Meta's SAM 2 (see README).

    python scripts/run_sam2.py --checkpoint sam2.1_hiera_base_plus.pt [--device cuda] [--limit 10 --out test/]
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handmatte.clip import DATA, Clip

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", type=Path, default=DATA / "sam_masks")
ap.add_argument("--limit", type=int, help="only the first N frames, to test the setup; skips later prompts, so masks are worse (use with --out)")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

predictor = build_sam2_video_predictor(args.config, args.checkpoint, device=args.device)
with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
    clip = Clip()
    count = min(args.limit or len(clip), len(clip))
    for i in range(count):                           # SAM 2 reads a folder of JPEGs
        cv2.imwrite(f"{tmp}/{i:05d}.jpg", clip.frames[i], [cv2.IMWRITE_JPEG_QUALITY, 95])
    start = time.time()
    state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=args.device == "cpu")
    for prompt in json.loads((DATA / "prompts.json").read_text()):
        if prompt["frame"] >= count:
            continue
        # x, y, label (1 = hand, 0 = not hand). "added_later" is a click on the index finger that the original run lacked
        p = np.array(prompt["points"] + prompt.get("added_later", []), np.float32)
        predictor.add_new_points_or_box(state, frame_idx=prompt["frame"], obj_id=1, points=p[:, :2],
                                        labels=p[:, 2].astype(np.int32))
    n = 0
    for i, _, logits in predictor.propagate_in_video(state):
        prob = torch.sigmoid(logits[0, 0].float()).cpu().numpy()
        cv2.imwrite(str(args.out / f"{i:04d}.png"), np.round(prob * 255).astype(np.uint8))
        n += 1
    seconds = time.time() - start
print(f"{n} frames in {seconds:.0f} s ({seconds / n:.2f} s/frame) on {args.device}")
