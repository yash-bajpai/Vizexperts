# cadcheck — CAD-vs-photo assembly check

Takes a CAD render that is already aligned to a photo of the real assembly, plus the part mask and labels exported with it, and decides for every bolt, nut and washer whether it is:

| Status | Meaning |
|---|---|
| **PRESENT** | The part's expected outline and edges show up in the photo |
| **MISSING** | They don't (empty hole, bare surface) |
| **UNCERTAIN** | Borderline score, or the part looks unlike its identical siblings (peer check). Needs a human look. |
| NOT_VISIBLE | Part is listed in the JSON but hidden in this view (not in the mask or too small) |

It is built for the `AI_sample_CAD` layout:

```
AI_sample_CAD/
  FG_00.png          CAD render, pose-aligned to the photo
  Mask_00_00.bmp     stencil mask: every pixel = StencilValue of the part
  0000.json          {"Mask_00_00.bmp": [{"Name": "M10_nuts_1", "StencilValue": 15}, ...]}
  BG_00.png          photo(s) to check; every BG_00*.png is checked
  BG_00_TestImage.png
  TestCase2/
    FG_00.png  Mask_00_00.bmp  0000.json  BG_00.png
```

---

## Setup (VS Code terminal)

Needs Python 3.9+. Open the `cadcheck` folder in VS Code, then open a terminal (`` Ctrl+` ``).

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

To check the install, run `cadcheck --version` (should print `cadcheck 0.2.0`) and `pytest -q` (41 tests should pass). The tests are fully synthetic and don't need the dataset. CI runs them plus `ruff` on Python 3.9 and 3.12, Ubuntu and Windows (`.github/workflows/tests.yml`).

If you don't want to install it, `pip install -r requirements.txt` and then run `python -m cadcheck ...` instead of `cadcheck ...`.

---

## Usage

### Check a whole dataset folder

```bash
cadcheck batch "path/to/AI_sample_CAD" --out results
```

This finds every `FG_XX.png` (in sub-folders too) and pairs it with `Mask_XX*.bmp`, the `*.json` and all `BG_XX*.png` next to it. Console output looks like this:

```
[FAIL] AI_sample_CAD/FG_00 | BG_00_TestImage.png   missing=2 uncertain=0 present=14 not_visible=13   (align dx=+1.5 dy=+4.5, 16.3s)
    MISSING   id=10   large_washer_1                           score=0.08 outline=0.05
    MISSING   id=24   hex nut style 1 gradeab_iso-7_BRep_1.021 score=0.25 outline=0.13
[FAIL] TestCase2/FG_00 | BG_00.png   missing=2 uncertain=0 present=9 not_visible=18   (align dx=-7.2 dy=-8.3, 10.0s)
    MISSING   id=30   Bolts_M8_2                               score=0.45 outline=0.44
    MISSING   id=31   Bolts_M8_1                               score=0.39 outline=0.28
```

### Check specific files

```bash
cadcheck check --render FG_00.png --mask Mask_00_00.bmp --labels 0000.json \
               --photo BG_00.png BG_00_TestImage.png --out results
```

### Check how a mask decodes

```powershell
cadcheck mask-info --mask "AI_sample_CAD\Mask_00_00.bmp" --labels "AI_sample_CAD\0000.json"
```

Prints which channel or byte packing the ids were read from, how many mask ids are in the JSON, ids found only on one side, and the area and bounding box of every id with its name and category. Run this first on new data.

### Outputs (in `--out`)

| File | What it is |
|---|---|
| `index.html` | **Start here.** One self-contained page (no external CSS/JS, thumbnails embedded) listing every photo as OK / CHECK / FAIL / ERROR, with counts, the overlay thumbnail (click for full size), links to the evidence image and JSON, the missing/uncertain parts, and filter buttons. Written by both `check` and `batch`. |
| `*__overlay.jpg` | Photo with every checked part outlined: green = present, red = missing, orange = uncertain |
| `*__evidence.jpg` | For each missing/uncertain part: CAD render crop next to photo crop. The outline on the photo crop is drawn where the part was actually tested, i.e. including the local alignment shift. For a missing part that shift has nothing to lock onto, so the outline can sit a little off the hole. |
| `*.json` | Full per-part result: status, score, all features, shift, alignment info |
| `summary.csv` | One row per part per photo, for Excel or pandas |

A photo that can't be processed (unreadable file, OpenCV error, ...) is reported as `[ERROR]` and listed as ERROR in `index.html`. The other photos of the case are still checked. If the case's shared inputs (labels, render, mask) are broken, all its photos are ERROR and `batch` continues with the next case.

### Exit codes (for scripts / CI)

`0` = at least one photo was checked · `1` = nothing could be checked (bad input, bad config, every photo failed) · `2` = with `--fail-on-missing`, at least one part is MISSING.

---

## How it decides

1. **Global alignment:** a small translation between render and photo is estimated from edge images (OpenCV ECC). It is rejected if it is larger than 5% of the image width.
2. **Local alignment per part:** the render's edge-direction pattern around the part is searched for within ±25% of the part size in the photo.
3. **Per-part evidence:**
   - `outline_recall`: share of the part's silhouette (taken from the mask) that appears in the photo as an edge running in the same direction. This is the main signal. An empty hole leaves a small round edge *inside* where the hex outline should be, so it scores low.
   - `edge_recall`: same, for all edges the render shows on the part.
   - `struct`: correlation of edge-direction fields, render vs photo.
   - `score = 0.60·outline + 0.25·edge + 0.15·min(1, struct/0.30)`. Score ≥ 0.50 → PRESENT, < 0.45 → MISSING, in between → UNCERTAIN.
4. **Peer check:** parts that share a base name (`M10_nuts_1..5`, `Large_washer-1..5`) should look alike in the photo (brightness vs surroundings, texture, contrast). A strong outlier is moved down one level, for example a bolt head that is painted over or scribbled on. This only happens if its outline match is at most `peer_protect_outline` (0.80) and the group has at least 3 parts. Note: a head that is painted over but keeps a crisp outline is detected as an outlier (`peer_z` in the JSON/CSV) but *protected* by that rule and stays PRESENT. Set `peer_protect_outline` to `1.0` to never protect.

Edge directions are compared polarity-invariantly. That matters because the render colours (yellow bolts, teal box) have nothing to do with the real colours.

---

## Tuning to your data (recommended)

The default thresholds were set on the 5 sample photos, using **approximate masks**. The real `Mask_00_00.bmp` files could not be downloaded when this was built (Drive connector limit of 10 MB). Re-tune once you've run on the real masks:

1. Run `batch` on your data.
2. Write a truth CSV listing the parts that are really missing. Unlisted parts are treated as present.
   ```csv
   case,photo,stencil,expected
   AI_sample_CAD/FG_00,BG_00_TestImage.png,<id of the removed bolt>,MISSING
   AI_sample_CAD/FG_00,BG_00_TestImage.png,<id of its washer>,MISSING
   AI_sample_CAD/FG_00,BG_00_TestImage3.png,<id of the scribbled bolt>,MISSING
   TestCase2/FG_00,BG_00.png,<id of top-left plate bolt>,MISSING
   TestCase2/FG_00,BG_00.png,<id of top-right plate bolt>,MISSING
   ```
   Look the ids up in `summary.csv` or on the overlay, where each part is labelled with its id. Copy `case` exactly from `summary.csv`. It matters here because both cases have a photo called `BG_00.png`.
3. Ask for suggested thresholds:
   ```bash
   cadcheck tune --summary results/summary.csv --truth truth.csv
   ```
4. Put them in a config file and use it:
   ```bash
   cadcheck init-config --out cadcheck.json      # edit present_threshold / missing_threshold
   cadcheck batch AI_sample_CAD --out results --config cadcheck.json
   ```

Other useful config keys:

| Key | Use |
|---|---|
| `check_categories` | Default `["bolt","nut","washer"]`. Add `"structure"` to also check plates/covers. |
| `category_overrides` | Regex → category, checked before the built-in rules, e.g. `{"stud": "bolt"}`. (Case 1's `hex nut style 1 gradeab_iso-7_BRep_1.0xx` parts are bolts; a built-in rule handles that.) |
| `min_area_px` | Skip parts that are barely visible |
| `global_align`, `local_search_frac` | Turn off or widen alignment if renders drift more |
| `global_align_motion` | `translation` (default), `euclidean` or `affine` |
| `peer_check`, `peer_z_threshold` | Turn the sibling comparison off or make it stricter |
| `peer_protect_outline` | Outline match above which a peer outlier is *not* downgraded. `1.0` = never protect |
| `peer_area_ratio` | **New.** Siblings are compared only if their visible area is within this factor of the group median (default 3). Keeps a bolt seen edge-on from being judged against bolts seen head-on |
| `outline_rotation_deg`, `outline_rotation_step_deg`, `outline_rotation_categories` | **New.** Also try the silhouette rotated by up to ±deg (step, default 5°) for these categories (default bolt, nut), because real heads aren't clocked like the CAD model. Default 0 = off (see results below). Only compact shapes are rotated |

New keys in 0.2.0: `peer_area_ratio`, `outline_rotation_deg`, `outline_rotation_step_deg`, `outline_rotation_categories`. Config files are now **validated** when loaded, and `cadcheck` exits with code 1 and lists every problem if any of these fail: `0 <= missing_threshold <= present_threshold <= 1`, `global_align_motion` is one of the three values above, `w_outline`/`w_recall`/`w_struct` are non-negative numbers, `struct_norm > 0`, `outline_rotation_deg` in 0..180, `outline_rotation_step_deg >= 1`, `peer_area_ratio >= 1`. Unknown keys are still rejected.

---

## What was verified, and known limits

Validated on the real `AI_sample_CAD` data (real masks, default config, `truth.csv` in this folder):

| Photo | Ground truth | cadcheck 0.2.0 | Verdict |
|---|---|---|---|
| Case 1 `BG_00.png` | all present | all PRESENT except id 27 **UNCERTAIN** (0.47) | OK: no false MISSING; see id 27 below |
| `BG_00_TestImage.png` | top-right bolt (id 24) + washer (id 10) missing | 24 MISSING (0.25), 10 MISSING (0.08), rest PRESENT | correct |
| `BG_00_TestImage2.png` | all present | all PRESENT | correct |
| `BG_00_TestImage3.png` | top-left bolt (id 25) scribbled: MISSING or UNCERTAIN; washer 7 present | 25 **PRESENT** (0.61), washer 7 PRESENT, id 27 UNCERTAIN | **not solved**, see below |
| TestCase2 `BG_00.png` | top-left/top-right plate bolts (ids 30, 31) missing; bottom plate bolts and side bolts present | 30 MISSING (0.449), 31 MISSING (0.39), 28/29 and side bolts PRESENT (0.67–1.00) | correct, thin margin on 30 |

Totals over 75 checked part instances: truly present: 68 PRESENT, 2 UNCERTAIN, **0 MISSING**; truly missing: 4 MISSING, 1 PRESENT (the scribbled head).

What the real data showed:

- **Masks:** 32-bit BMP, id in the **R** channel only (B = G = 0), all mask ids in the JSON, no blended values. The odd-looking bounding boxes of some ids in `mask-info` are slivers of parts behind the plate that show through gaps. They are genuine render visibility, not noise.
- **The 11 `hex nut style 1 gradeab_iso-7_BRep_1.0xx` parts are bolts.** Ids 22–26 are the five hex heads on the front plate, and id 32 is a threaded shank whose real nut is `M8_nuts_3`. A rule in `io._CATEGORY_RULES` now classes them as `bolt`.
- **Id 27** is one of those bolts seen edge-on at the left edge of the box (3,107 px). In the photos it can't be seen (the camera pose differs slightly at that edge), so UNCERTAIN is the honest answer. In 0.1.0 logic it came out **MISSING** because the peer check compared this sliver with the five head-on bolts. Fix: `peer_area_ratio` (default 3) leaves parts whose visible area is far from the group median out of the peer comparison.
- **Thresholds were not changed.** `cadcheck tune` suggests `missing_threshold=0.62, present_threshold=0.66`, but only because of the scribbled head (0.61). Those values would turn the *clean* id 25 in `BG_00.png` (0.58) and other present heads (0.51–0.64) into MISSING/UNCERTAIN. Without that sample, the highest missing score is 0.449 (TestCase2 id 30) and the lowest present scores are 0.47 (id 27, not visible) and 0.51 (id 32). The defaults 0.45/0.50 already sit in that gap, and five photos don't support a better-placed cut. **The margin is thin:** id 30 is 0.001 below `missing_threshold`. A slightly different photo of an empty hole could come out UNCERTAIN; it should not come out PRESENT.
- **Why case-1 heads score only ~0.6:** real bolts aren't clocked like the CAD model, so the photo's hex is rotated relative to the render's. `outline_rotation_deg` (off by default) tries the silhouette rotated by up to ±N°. On this data (N = 30) it raised present heads by 0.03–0.08, but it also raised the empty holes (id 30: 0.449 → 0.461, id 31: 0.39 → 0.45). Not a clear win, so it stays off. Try it on data with larger clocking differences.

**Unsolved: the scribbled head (`BG_00_TestImage3.png`, id 25).** The marker covers the head but the hex outline stays crisp, so every outline/edge feature still says "present" (0.61 vs 0.58 when clean). The peer check sees it as darker and flatter than its four siblings, but only at peer_z 3.31. The clean top-right head (24) scores 2.82 in every unmodified photo, and the threshold is 4.0. Lowering `peer_z_threshold` to ~3 would catch it with a 0.5 margin fitted to this one sample, and would likely flag clean bolts in the next photo, so it was **not** done. A defaced-but-present head needs an appearance model (e.g. the classifier suggested at the end of this README), not a threshold tweak.

Before 0.2.0, with approximate (circular stand-in) masks, 0.1.0 reported id 25 UNCERTAIN. That result did not hold up on the real masks.

Limits:

- **The render must already be aligned to the photo** (as in your data). The tool corrects only small offsets. It does not estimate the camera pose itself.
- One view only: a bolt hidden in this view is reported NOT_VISIBLE, not missing.
- It checks *presence*, not *correctness*. An M8 bolt in an M10 hole, or a loose bolt, will likely pass.
- Classical computer vision: strong glare, heavy dirt or very low resolution (part under ~40 px across) lowers reliability. Those cases tend to land in UNCERTAIN rather than flipping silently.
- Dataset quirks it handles: the JSON key doesn't need to match the mask file name (TestCase2 says `0000_00.bmp`); 8/16/24/32-bit BMP or PNG masks; ids in one channel only (the real `AI_sample_CAD` masks use **R**) or repeated in every channel; ids **> 255 packed across channels** (B = low byte, G = next, R = next, which is how a little-endian 32-bit integer comes out of OpenCV, or R = low, G = high); masks with ids multiplied by a constant. The decoder picks whichever reading matches the most JSON ids. `mask-info` shows which one it picked.
- Performance: the mask is read once per case, and part areas and bounding boxes are found in one pass over the image (about 0.2 s for a 12 MP mask with 60 parts, versus about 2 s for per-part scans before).

## Next step if accuracy needs to go up

Train a small classifier on part crops (render crop + photo crop → present/missing). You can generate training data the same way the test images were made: paint out or paste in bolts. `summary.csv` plus the bounding boxes in the JSON give you the crops. `inspect.py::_score_part` is where to plug it in.

## Project layout

```
cadcheck/
  cli.py      commands: check, batch, tune, mask-info, init-config
  io.py       loading images, masks (channel / byte-packing detection), labels; dataset discovery
  inspect.py  one-pass part geometry, alignment, per-part scoring, peer check
  report.py   overlay / evidence images, JSON, CSV, index.html
  tune.py     threshold suggestions from a truth CSV
  config.py   all tunable settings + validation
tests/        synthetic tests (pytest), no dataset needed
.github/workflows/tests.yml   ruff + pytest on Python 3.9 / 3.12, Ubuntu / Windows
```

## Changes in 0.2.0

- Masks: ids > 255 packed across 8-bit channels are decoded; new `mask-info` command.
- Mask read once per case; part areas/bounding boxes in one pass; overlay contours from bbox crops.
- A failing photo no longer aborts its case; `batch`/`check` exit 1 only if nothing could be checked; OpenCV errors are caught.
- Evidence sheet: empty crops skipped before drawing; photo-side outline drawn with the local shift; crops keep their aspect ratio.
- New `index.html` report.
- `Config.validate()`, called on load.
- `peer_protect_outline` now means "protect if outline is *above* this", as documented (`1.0` = never protect). Before, parts exactly at the value were protected too.
- Validated on the real masks: category rule for the `…_BRep_1.0xx` bolts, `peer_area_ratio` (removes the false MISSING on edge-on bolt 27), optional `outline_rotation_deg`; thresholds unchanged (see results).
- Lint-clean under `ruff --select E,F,W,B,UP,SIM`; 41 tests; CI workflow.
