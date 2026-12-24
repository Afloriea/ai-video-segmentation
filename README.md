# Evaluating Meta AI's Vision Foundation Model for Video Segmentation

An applied AI study: can Meta AI's **Segment Anything Model 2 (SAM 2)**, used zero-shot with a few prompts, replace classic computer vision for cutting a moving hand out of video? It was tested against hand-written colour rules and GrabCut on the same 244 frames. The remaining errors were traced to their causes, and the best version was used in a finished animation.

**Keywords:** Computer Vision · Vision Foundation Models · Meta AI Segment Anything · Zero-Shot Video Segmentation · Visual Prompting · Model Evaluation · Error Analysis · Image Matting

**Tools:** Python · PyTorch · OpenCV · NumPy

![Phone footage on the left, finished composite on the right](docs/demo.gif)

[Full-size result (MP4, 1080 px)](docs/composite.mp4)

---

## Summary

| | |
|---|---|
| **Question** | Which method gives a usable outline of a moving hand when the scene's colours are misleading, and what still has to be fixed afterwards? |
| **Test clip** | 244 frames at 60 fps, 1080 px, one hand, plus one photo of the empty table |
| **Model** | Meta AI SAM 2.1 (base+ checkpoint), a promptable vision foundation model, used zero-shot |
| **Baselines** | Hand-written colour rules and GrabCut |
| **Main finding** | The colour rules barely flickered, yet their shape differed from the final outline by 9.7 % of the hand's area on average. GrabCut differed by 3.7 % and SAM 2's raw masks by 0.8 % |
| **Second finding** | The model was sensitive to its prompts. One extra click on the index finger removed an error that otherwise came and went between frames |
| **Status** | One clip, no hand-labelled masks yet, so the numbers are differences and not accuracy scores |

The model is used as released, with no training or fine-tuning.

---

## Research questions

1. How far can colour alone go when the background is known?
2. Does a pretrained foundation model give a better outline than a classic method started from the same colour mask?
3. What errors remain in the best method, and where do they come from?
4. How sensitive is the model to its prompts, the clicks that tell it what to track?

## Test setup

A phone films a table from above. A hand holds a business card, puts it down and leaves. The card is later replaced by a photo. The clip is short but has three known difficulties:

- **The card colours the skin.** The thumb tip picks up blue light and stops looking like skin.
- **The hand colours the table.** Its shadow is warmed by light off the skin and starts to look like skin.
- **Sharp and blurred edges in one clip.** The hand rests, then leaves quickly.

| Method | How it was set up |
|---|---|
| **Colour rules** | Skin colour that is absent from the empty-table photo, plus rules for holes and stray pieces. Seven rules in the last version |
| **GrabCut** | OpenCV, run on each frame, started from the colour-rule mask |
| **SAM 2, raw** | SAM 2.1 base+ video predictor, 15 clicks on three frames, mask thresholded at 0.5 |
| **SAM 2 + clean-up** | The same masks, snapped to the edges in the picture, with specks and pinholes removed |

**What was measured.** There are no hand-labelled masks, so two measures that need none were used:

- **Movement at rest.** For 27 pairs of frames the hand is still, so any change in the outline is error. Reported in pixels.
- **Difference from the final outline.** Pixels that disagree with the final version, as a share of the hand's area. The final outline was checked by eye but comes from SAM 2, so this measure favours SAM 2 by design.

Every frame of the composite was also inspected at four zoom levels.

---

## Results

### 1. Comparing the outlines

![Outlines from four methods drawn on the same frames](docs/outlines.jpg)

| Method | Movement at rest (px) | Difference from final, mean | Median | Frames more than 5 % off |
|---|---|---|---|---|
| Colour rules | 0.19 | 9.7 % | 7.7 % | 242 of 244 |
| GrabCut | 0.34 | 3.7 % | 1.7 % | 33 of 244 |
| SAM 2, raw | 0.17 | 0.8 % | 0.7 % | 1 of 244 |
| SAM 2 + clean-up (final) | 0.17 | reference | | |

- **The colour rules fail on shape.** At rest they move about as little as SAM 2, so smoothing over time would not fix them.
- **GrabCut repairs much of the shape but is the least steady.** It solves every frame from scratch.
- **The clean-up changes under 1 % of the area,** nearly all of it along the edge, which is where the visible defects were.

### 2. What the difference looks like in the composite

![Six moments, each with the footage, both alpha masks and both results](docs/comparison.jpg)

The colour rules lose the underside of the thumb where it is in shadow (frames 84 to 204), miss a dark finger (36) and take shadow for hand (232). They had grown to seven rules by then, and each new rule had repaired one place and broken another.

### 3. Errors left in the best method

Checking the SAM 2 version frame by frame turned up ten defects. Three of them:

![Three defects before and after](docs/fixes.jpg)

Most came from three sources: SAM 2's 256 px mask grid, colour readings over the blue card, and motion blur. All ten, with causes and fixes, are in the [process log](docs/process-log.md).

### 4. Prompt sensitivity

None of the 15 clicks was on the index finger. To see whether that mattered, SAM 2 was run again on the first four frames in three conditions and compared with the stored masks (IoU, 1 = identical):

| Condition | Frame 1 | Frame 2 | Frame 3 |
|---|---|---|---|
| Original footage, original clicks | 0.999 | 0.999 | 0.999 |
| Card repainted, original clicks | 0.813 | 0.995 | 0.814 |
| Card repainted, one more click on the index finger | 0.995 | 0.995 | 0.996 |

Frame 0 is left out because its stored mask is the torn one shown above. Values are in [`results/click_test.csv`](results/click_test.csv).

Repainting the card's print and re-encoding the clip does not change the finger itself, yet it was enough to make the finger disappear on every other frame. One more click made the result stable. The original run had been close to failing without showing it, which is a reason to put a click on every separate part of an object.

### 5. Speed

SAM 2.1 base+ took 47 minutes for 244 frames on a laptop CPU (Intel i3-1215U), about 9 s per frame once running. It has not been timed on a GPU.

---

## Conclusions

- For this clip, **the pretrained foundation model was the better source for the outline**, and colour remained useful for the outer few pixels, where the model's mask is too coarse.
- **Steadiness and correctness have to be checked separately.** The colour rules passed one and failed the other.
- **Playing the video was not enough to judge quality.** The ten defects were found by inspecting single frames.

## From outline to composite

![The five stages for one frame](docs/layers.jpg)

1. **Outline.** SAM 2's probability is snapped to the edges in the picture with a guided filter.
2. **Alpha.** Each edge pixel is a mix of hand and background. The background is known from the empty-table photo, so the share of hand can be calculated from colour. Over the blue card that fails, and SAM 2's own soft edge is used.
3. **Hand colour.** Mixed edge pixels take their colour from further inside the hand, which removes the white table from the rim.
4. **Shadow.** Wherever the table got darker than in the empty photo, the new scene is darkened by the same amount.
5. **Composite.** The photo follows the card's tracked position, and the hand goes on top.

## Limitations

- **One clip, one hand, one table.** Several thresholds were tuned on this footage. The results may not hold for another skin tone, background or light.
- **No ground truth.** The comparison shows differences from an accepted result, not accuracy.
- **GrabCut depends on its start.** It was given the colour-rule mask and might do better with another one.
- **The click test covers four frames,** and the first condition needs the original footage, which is not published.

## Next tests

1. Draw about ten masks by hand, without starting from any model's output, and score every method on IoU and edge accuracy.
2. Run SAM 2 tiny, base+ and large on a GPU to see what accuracy costs in time.
3. Repeat on a second clip with a different hand and background.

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
├── compare_outlines.py  the numbers in the first results table
├── make_figures.py      every figure in this README
└── run_sam2.py          regenerates the SAM 2 masks (optional)
data/               clip, empty table, SAM 2 masks, prompts, poses, background, photo
results/            outlines.csv (one row per frame and method), click_test.csv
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
