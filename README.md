# Cutting a Real Hand out of Phone Footage with SAM 2

A real hand, filmed on a phone, puts a photo into a stamp album that exists only as a web animation. This repository is the computer-vision part: finding the hand in every frame, cutting it out cleanly and placing it in the new scene. Hand-written colour rules came first and stopped improving, so the outline was moved to Meta's SAM 2, with classic matting kept for the edges, motion blur and shadows.

**Skills shown:** video segmentation with a pretrained model (SAM 2) · click prompting · alpha matting · OpenCV and NumPy · comparing methods without ground truth · frame-by-frame error analysis

![Phone footage on the left, finished composite on the right](docs/demo.gif)

[Full-size result (MP4, 1080 px)](docs/composite.mp4)

---

## At a glance

| | |
|---|---|
| **Goal** | Make a filmed hand look as if it belongs in an animated scene, with no visible cut-out edge |
| **Input** | 244 frames (4 s) of 1080 px phone video, one photo of the empty table |
| **Method** | SAM 2.1 video predictor for the shape, colour-based matting for the outer few pixels |
| **Result** | Used at 60 fps in the finished animation. Ten defects were found by checking every frame up close, and fixed |
| **Main finding** | The colour rules barely flickered, yet their shape differed from the final outline by 9.7 % of the hand's area on average. SAM 2's raw masks differed by 0.8 % |
| **Type of project** | Applied computer vision. SAM 2 is used as released, and no model was trained |

---

## The problem

The hand holds a business card, which is replaced by a photo. Three things make the cut-out hard:

- **The card colours the skin.** The thumb tip picks up blue light and stops looking like skin.
- **The hand colours the table.** Its shadow is warmed by light off the skin and starts to look like skin.
- **Everything moves.** Edges are sharp while the hand rests and smeared when it leaves.

## Colour rules against SAM 2

![Six moments, each with the footage, both alpha masks and both results](docs/comparison.jpg)

The first version picked skin by colour and compared it with the empty table. It grew to seven rules, and each new rule repaired one place and broke another. The underside of the thumb, in shadow, was eaten away (frames 84 to 204), a dark finger went missing (36), and shadow was taken for hand (232).

SAM 2 finds the hand by shape and context and remembers it from frame to frame. It was given 15 clicks on three frames. Colour still has a job, but a smaller one: it places the outer few pixels, where SAM 2's mask is too coarse.

![Outlines from four methods drawn on the same frames](docs/outlines.jpg)

## How it works

![The five stages for one frame](docs/layers.jpg)

1. **Outline.** SAM 2 tracks the hand. Its mask is predicted on a 256 px grid, so the probability is first snapped to the edges in the picture with a guided filter.
2. **Alpha.** Each edge pixel is a mix of hand and background. The background is known from the empty-table shot, so the share of hand can be calculated from colour. Over the blue card that calculation fails, and SAM 2's own soft edge is used there.
3. **Hand colour.** Mixed edge pixels take their colour from further inside the hand, which removes the white table from the rim.
4. **Shadow.** Wherever the table got darker than in the empty shot, the new scene is darkened by the same amount.
5. **Composite.** The photo follows the card's tracked position, and the hand goes on top.

## What only showed up frame by frame

The first SAM 2 composite still had visible defects around the edges. Every hand frame was laid out at four zooms and checked after each round of fixes. That turned up ten defects. Three of them:

![Three defects before and after](docs/fixes.jpg)

All ten, with causes and fixes, are in the [process log](docs/process-log.md).

## Results

There are no hand-labelled masks for this clip, so these numbers are **not accuracy scores**. Two things can be measured without labels:

| Method | Movement at rest (px) | Difference from final outline, mean | Median | Frames more than 5 % off |
|---|---|---|---|---|
| Colour rules | 0.19 | 9.7 % | 7.7 % | 242 of 244 |
| GrabCut, started from the colour rules | 0.34 | 3.7 % | 1.7 % | 33 of 244 |
| SAM 2, raw | 0.17 | 0.8 % | 0.7 % | 1 of 244 |
| SAM 2 + clean-up (final) | 0.17 | – | – | – |

- **Movement at rest:** for 27 frame pairs the hand is still, so any change in the outline is error. Lower is better.
- **Difference from final outline:** pixels that disagree with the final outline, as a share of the hand's area. The final outline was checked by eye, but it comes from SAM 2, so this column favours SAM 2 by design.

What the numbers say:

- **Flicker was not the problem with the colour rules.** At rest they move about as little as SAM 2. The shape is what is wrong, and a smoother filter would not have helped.
- **GrabCut repairs much of the shape but is the least steady,** because it solves every frame from scratch.
- **The clean-up changes under 1 % of the area,** nearly all of it along the edge, which is where the visible defects were.

**Speed.** SAM 2.1 base+ took 47 minutes for 244 frames on a laptop CPU (Intel i3-1215U), about 9 s per frame once running. That is fine for one clip and too slow for trying things out. It has not been timed on a GPU.

## Limitations and next steps

- **One clip, one hand, one table.** Several thresholds were tuned on this footage and would need checking on another skin tone or background.
- **No ground truth yet.** The next step is to draw about ten masks by hand, without starting from any model's output, and score all methods on IoU and edge accuracy.
- **Only one model size was run.** SAM 2 tiny and large on a GPU would show what accuracy costs in time.
- **The clicks matter.** No click was placed on the index finger, and that caused the torn first frame shown above. One click per finger would have avoided it.
- **It relies on a controlled shot:** fixed phone, empty-table photo, and a card with one flat colour.

---

## Repository

```
src/handmatte/
├── clip.py         loads the clip, plate, poses and masks; geometry
├── outline.py      the hand's outline: colour rules, GrabCut, SAM 2 clean-up
├── matting.py      alpha, hand colour and shadow
└── compose.py      final composite
scripts/
├── render.py            writes the composite video
├── compare_outlines.py  the numbers in the results table
├── make_figures.py      every figure in this README
└── run_sam2.py          regenerates the SAM 2 masks (optional)
data/               clip, empty table, SAM 2 masks, prompts, poses, background, photo
results/            outlines.csv, one row per frame and method
docs/               figures and process log
```

## Run it

Python 3.10 or newer. The SAM 2 masks are included, so PyTorch is not needed.

```bash
pip install -r requirements.txt
python scripts/render.py              # output/composite.mp4
python scripts/compare_outlines.py    # results table
python scripts/make_figures.py        # docs/
```

Run them in this order: the demo GIF is made from the rendered frames. On an i3 laptop the render takes about six minutes and the other two about two minutes each. To regenerate the masks, install [SAM 2 from Meta's repository](https://github.com/facebookresearch/sam2) with its `sam2.1_hiera_base_plus.pt` checkpoint, then:

```bash
python scripts/run_sam2.py --checkpoint path/to/sam2.1_hiera_base_plus.pt
```

## About the data

- The card in the footage was a real business card. **Its print has been removed and repainted as plain colour** in every frame. The stored masks were made from the original frames with 15 clicks. `run_sam2.py` adds one click on the index finger, because without it that finger drops out on some frames of the repainted clip. With it, the first four frames match the stored masks (IoU above 0.99); the full clip has not been re-run.
- The streaks at the edges of the clip are repeated border pixels: the square crop reaches a little past the original video.

## Credits

- **SAM 2:** Ravi et al., [*SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714), Meta, 2024. Code and checkpoints under Apache 2.0.
- **Guided filter:** He, Sun and Tang, *Guided Image Filtering*, ECCV 2010. **GrabCut:** Rother, Kolmogorov and Blake, SIGGRAPH 2004.
- **Photos** from [Unsplash](https://unsplash.com/license): Luca Micheli (the photo in the hand); Rod Long, Haris Khan, T. Selin Erkan, Haseeb Jamil, Adam Vradenburg and Adam Jang (the album's stamps).
- Code is under the [MIT License](LICENSE). The photos keep their own licence.
