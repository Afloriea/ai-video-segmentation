# Process log

The working record behind the study: what was tried, what broke, and what fixed it. Questions, setup and results are in the [README](../README.md).

Frame numbers refer to `data/clip.mp4` (0 to 243).

## 1. Footage

A phone looks straight down at a table. A hand holds a business card above it, puts it down and leaves. The card is only a stand-in: half of it is flat blue, which is easy to track, and the photo is laid over it later.

The first shoot had to be thrown away. The card moved too far across the frame and hardly got smaller, so no photo size kept both the landed photo and the arm's entry inside the picture. In the second shoot the card starts halfway to the phone and lands about half a card away. It shrinks to a bit under half its size, which reads as being put down.

A frame of the empty table (the *clean plate*) was shot as well. The background behind the hand is therefore known, and that makes the edge calculation possible.

## 2. Colour rules

The first cut-out used only colour.

| Version | What changed | What was still wrong |
|---|---|---|
| 1 | Skin colour that is not in the clean plate, edge softened over about 12 px | All edges blurry, pale haze on the dark page, thumb tip see-through over the card |
| 2 | Known-background matting on chroma, narrow edge | Table in the hand's warm shadow read as part hand; thumb lit blue by the card read half transparent |
| 3 | Skin picked by saturation instead of warmth, holes filled only if pinkish, anything not blue on the card counts as hand | A pale strip of table between thumb and index was filled in as if it were a nail; the index fingertip was cut off where it presses on the card |

Version 3 had seven rules, and each fix broke something elsewhere. The cause was the same every time: the outline itself came from colour, and in this footage colour is misleading in exactly the places that matter. Skin turns blue next to the card, and the table turns skin-coloured next to the hand.

## 3. Choosing a segmentation model

| Option | Decision | Reason |
|---|---|---|
| GrabCut | No | Still a colour model, one frame at a time, no memory |
| RVM, BackgroundMattingV2 | No | Made for people and portraits |
| MediaPipe Hands | No | Returns 21 keypoints, not an outline |
| rembg | No | Finds the main object, so it would likely take the card along with the hand |
| **SAM 2 video predictor** | **Yes** | Finds the shape from clicks and carries it through the clip with memory |

These choices were made from what each tool is designed to do. Only GrabCut was run on this clip afterwards (see the README).

SAM 2.1 comes in several sizes. The *base+* checkpoint was used: masks have the same resolution in every size, and *large* was too slow without a GPU.

## 4. Prompts

Fifteen clicks on three frames (0, 45 and 186): the thumb, the back of the hand, the fingers and a knuckle in shadow as *hand*; the card's blue half, its white half and the table as *not hand*. They are in [`data/prompts.json`](../data/prompts.json).

A prompted frame's mask is built from its own clicks alone, so every prompted frame needs a full set of clicks and not just a correction.

## 5. Problems found by looking at every frame

SAM 2 fixed the strip between the fingers and the cut fingertip straight away. The first composite still was not clean. Every hand frame was laid out at four zooms (whole frame, fingertip, thumb-index gap, curled fingers) and checked, and the sheets were rebuilt after each round of fixes.

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | Hole torn through the index finger on the first frame | None of the clicks was on that finger, and the first frame has no memory to fall back on | Use the second frame's mask (see below for the better fix) |
| 2 | Specks beside the hand, pinholes in it | Noise in the mask | Keep the largest piece, fill holes under 64 px |
| 3 | Outline zig-zags inside the true edge | SAM 2 predicts on a 256 px grid | Snap the probability to the frame's own edges with a guided filter before thresholding |
| 4 | Thin fingertip under the card partly missing | SAM 2 is unsure there (0.1 to 0.5) | On the table, let chroma decide those pixels |
| 5 | Grey-violet rim on the thumb over the card | The card in the thumb's shadow reads as part skin | Over the card, use SAM 2's own soft edge as the alpha |
| 6 | Pale rims around the fingers | Removing the table's colour from edge pixels needs an exact alpha | Mixed pixels take the hand's colour from further inside |
| 7 | Cloudy fringe on the curled fingers as the hand leaves | Fast motion blur, read pixel by pixel | Smooth alpha and shadow by how far the hand moves |
| 8 | A still thumb goes blurry for one frame | One-frame flicker in the mask read as fast motion | Median of the motion over five frames |
| 9 | A step cut through the index finger | The card's straight edge showed past the photo | Move the photo to the card's right end |
| 10 | Fingers run on as straight bars below the footage | The last row of pixels was repeated | Mirror the picture, and continue the outline along its slope |

**Defect 1, looked at again later.** Re-running SAM 2 on the published clip, where the card's print is painted over, made the index finger drop out on every other frame. The same script on the original frames gave the stored masks back (first four frames: IoU above 0.998 on all but the prompted one). One extra click on the index finger settled it: IoU with the stored masks was above 0.99 on all four frames tested, the first one included. The original clicks had left that finger to a guess that only just went the right way. The rule for next time is one click on every finger. The extra click is marked `added_later` in `data/prompts.json`.

Some automatic checks gave false alarms. A search for pale edges flagged frames where the bright spot was a snowy stamp in the background, so flagged frames were looked at before anything was changed.

## 6. Timing

The plan was to cut a second in which the hand seemed to rest. Measured frame by frame, the hand is still for only about 0.45 s (frames 183 to 210). Before that the fingers are still pushing the photo into place by about 30 px, and a cut there would have been visible. In the published animation only the still part is shortened, to 0.1 s. The code in this repository plays the clip as it was shot.
