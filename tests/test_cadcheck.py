"""Synthetic tests: a grey plate with hex bolts. One bolt is removed from the
'photo' (leaving a hole) and must come out MISSING; the others PRESENT."""

import json
import re
import struct
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

from cadcheck.cli import main
from cadcheck.config import Config
from cadcheck.inspect import MISSING, PRESENT, UNCERTAIN, PartResult, inspect_photo, part_stats, peer_group
from cadcheck.io import categorise, decode_stencil, discover_cases, load_labels, load_stencil
from cadcheck.report import PhotoEntry, draw_evidence, write_index

H, W = 900, 1200
BOLTS = {11: (300, 250), 12: (900, 250), 13: (300, 650), 14: (900, 650)}
R = 60


def hexagon(cx, cy, r, rot=0.0):
    a = np.deg2rad(np.arange(0, 360, 60) + rot)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.int32)


def make_scene(tmp: Path, missing=(14,)):
    rng = np.random.default_rng(0)
    render = np.full((H, W, 3), (120, 90, 40), np.uint8)       # CAD colours
    photo = np.full((H, W, 3), 128, np.uint8)                   # grey paint
    photo = cv2.add(photo, rng.integers(0, 8, photo.shape, dtype=np.uint8))
    stencil = np.zeros((H, W), np.uint8)
    cv2.rectangle(stencil, (100, 100), (1100, 800), 2, -1)      # plate
    cv2.rectangle(render, (100, 100), (1100, 800), (110, 60, 120), -1)
    cv2.rectangle(photo, (100, 100), (1100, 800), (100, 100, 100), -1)
    for sv, (cx, cy) in BOLTS.items():
        h = hexagon(cx, cy, R, rot=sv * 7)
        cv2.fillPoly(stencil, [h], sv)
        cv2.fillPoly(render, [h], (0, 200, 220))
        if sv in missing:
            cv2.circle(photo, (cx + 3, cy - 2), int(R * 0.55), (70, 70, 70), -1)   # empty hole
        else:
            # real bolt: lighter head, slightly shifted (imperfect alignment), embossed marks
            hp = hexagon(cx + 4, cy + 3, R, rot=sv * 7)
            cv2.fillPoly(photo, [hp], (185, 185, 185))
            cv2.polylines(photo, [hp], True, (60, 60, 60), 2)
            cv2.putText(photo, "8.8", (cx - 20, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
    paths = {
        "render": tmp / "FG_00.png", "photo": tmp / "BG_00.png",
        "mask": tmp / "Mask_00_00.bmp", "labels": tmp / "0000.json",
    }
    cv2.imwrite(str(paths["render"]), render)
    cv2.imwrite(str(paths["photo"]), photo)
    # 32-bit BMP with the id in every colour channel and alpha 255, like the dataset
    cv2.imwrite(str(paths["mask"]), cv2.merge([stencil, stencil, stencil, np.full_like(stencil, 255)]))
    labels = [{"NodeId": 0, "Name": "Box", "StencilValue": 2}] + [
        {"NodeId": 0, "Name": f"Bolts_M10_{i}", "StencilValue": sv} for i, sv in enumerate(BOLTS, 1)
    ]
    # key deliberately different from the mask file name (as in TestCase2)
    paths["labels"].write_text(json.dumps({"0000_00.bmp": labels}))
    return paths


def test_categorise():
    assert categorise("M10_nuts_5") == "nut"
    assert categorise("hex nut style 1 gradeab_iso-7_BRep_1.019") == "bolt"  # see io._CATEGORY_RULES
    assert categorise("hex nut M8") == "nut"
    assert categorise("Bolts_M8_6") == "bolt"
    assert categorise("Large_washer-2") == "washer"
    assert categorise("Side cover-1") == "structure"
    assert categorise("slanted_plate") == "structure"
    assert categorise("thing", {"thing": "bolt"}) == "bolt"


def test_peer_group():
    assert peer_group("M10_nuts_5") == "m10_nuts"
    assert peer_group("Large_washer-2") == "large_washer"
    assert peer_group("hex nut style 1 gradeab_iso-7_BRep_1.019") == "hex nut style 1 gradeab_iso-7_brep"


def test_mask_loading(tmp_path):
    p = make_scene(tmp_path)
    parts = load_labels(p["labels"])
    st = load_stencil(p["mask"], set(parts))
    assert st.ndim == 2 and set(np.unique(st)) == {0, 2, 11, 12, 13, 14}


def test_scaled_mask(tmp_path):
    m = np.zeros((50, 50), np.uint8)
    m[10:20, 10:20] = 3 * 8
    m[30:40, 30:40] = 5 * 8
    cv2.imwrite(str(tmp_path / "m.png"), m)
    st = load_stencil(tmp_path / "m.png", {3, 5})
    assert set(np.unique(st)) == {0, 3, 5}


def test_missing_bolt_detected(tmp_path):
    p = make_scene(tmp_path, missing=(14,))
    parts = load_labels(p["labels"])
    render, photo = cv2.imread(str(p["render"])), cv2.imread(str(p["photo"]))
    st = load_stencil(p["mask"], set(parts), photo.shape[:2])
    results, info, _, _ = inspect_photo(render, photo, st, parts, Config())
    status = {r.stencil: r.status for r in results}
    assert status[14] == MISSING, results
    for sv in (11, 12, 13):
        assert status[sv] == PRESENT, [r for r in results if r.stencil == sv]


def test_cli_batch(tmp_path):
    data = tmp_path / "data" / "case"
    data.mkdir(parents=True)
    make_scene(data, missing=(12,))
    out = tmp_path / "out"
    code = main(["batch", str(tmp_path / "data"), "--out", str(out), "--fail-on-missing", "--quiet"])
    assert code == 2
    assert (out / "summary.csv").exists()
    js = list(out.glob("*.json"))
    assert js and json.loads(js[0].read_text())["missing"] == ["Bolts_M10_2"]
    assert list(out.glob("*__overlay.jpg")) and list(out.glob("*__evidence.jpg"))


def test_tune(tmp_path):
    data = tmp_path / "data" / "case"
    data.mkdir(parents=True)
    make_scene(data, missing=(12,))
    out = tmp_path / "out"
    main(["batch", str(tmp_path / "data"), "--out", str(out), "--quiet"])
    truth = tmp_path / "truth.csv"
    truth.write_text("photo,stencil,expected\nBG_00.png,12,MISSING\n")
    from cadcheck.tune import tune
    txt = tune(out / "summary.csv", truth)
    assert "Suggested" in txt


def test_bad_config_key(tmp_path):
    c = tmp_path / "c.json"
    c.write_text('{"nope": 1}')
    with pytest.raises(ValueError):
        Config.load(c)


# --------------------------------------------------------------------------- #
# helpers for the tests below
# --------------------------------------------------------------------------- #
def load_scene(p):
    parts = load_labels(p["labels"])
    render, photo = cv2.imread(str(p["render"])), cv2.imread(str(p["photo"]))
    return parts, render, photo, load_stencil(p["mask"], set(parts))


def shift_image(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def write_bmp32(path, ids):
    """32-bit BI_RGB BMP whose pixels are little-endian uint32 ids, as a renderer's stencil export."""
    ids = np.ascontiguousarray(ids, dtype="<u4")
    h, w = ids.shape
    data = ids[::-1].tobytes()  # BMP rows are stored bottom-up
    header = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
    header += struct.pack("<IiiHHIIiiII", 40, w, h, 1, 32, 0, len(data), 2835, 2835, 0, 0)
    Path(path).write_bytes(header + data)


# --------------------------------------------------------------------------- #
# global alignment
# --------------------------------------------------------------------------- #
def test_global_alignment_shifted_photo(tmp_path):
    p = make_scene(tmp_path, missing=(14,))
    parts, render, photo, st = load_scene(p)
    _, info0, _, _ = inspect_photo(render, photo, st, parts, Config())
    shifted = shift_image(photo, 10, -8)
    results, info, _, _ = inspect_photo(render, shifted, st, parts, Config())
    ga, ga0 = info["global_align"], info0["global_align"]
    assert ga["applied"] and ga0["applied"]
    # the warp maps photo -> render, so moving the photo by (+10, -8) moves it by (-10, +8)
    assert abs((ga["dx"] - ga0["dx"]) + 10) < 1.5, ga
    assert abs((ga["dy"] - ga0["dy"]) - 8) < 1.5, ga
    status = {r.stencil: r.status for r in results}
    assert status == {11: PRESENT, 12: PRESENT, 13: PRESENT, 14: MISSING}, results
    # after global alignment only a small residual is left for the local search on present parts
    # (the missing bolt has nothing to lock onto, so its search position is arbitrary)
    present = [r for r in results if r.status == PRESENT]
    assert all(abs(r.shift[0]) <= 4 and abs(r.shift[1]) <= 4 for r in present), [r.shift for r in present]


# --------------------------------------------------------------------------- #
# peer check
# --------------------------------------------------------------------------- #
def test_peer_check_flags_painted_part(tmp_path):
    p = make_scene(tmp_path, missing=())
    parts, render, photo, st = load_scene(p)
    cx, cy = BOLTS[13]
    # paint bolt 13 flat in its own head colour: outline kept, markings/texture gone
    cv2.fillPoly(photo, [hexagon(cx + 4, cy + 3, R + 2, rot=13 * 7)], (185, 185, 185))

    # default config: the outlier is measured, but its perfect outline protects it
    results, _, _, _ = inspect_photo(render, photo, st, parts, Config())
    by_id = {r.stencil: r for r in results}
    assert by_id[13].features["peer_z"] > Config().peer_z_threshold
    assert all(by_id[s].features["peer_z"] < 1.0 for s in (11, 12, 14))
    assert by_id[13].status == PRESENT and not by_id[13].features.get("peer_outlier")

    # protection off (1.0 = never protect): the painted part is flagged, its siblings are not
    cfg = Config()
    cfg.peer_protect_outline = 1.0
    results, _, _, _ = inspect_photo(render, photo, st, parts, cfg)
    by_id = {r.stencil: r for r in results}
    assert by_id[13].features.get("peer_outlier") is True
    assert by_id[13].status == UNCERTAIN
    for s in (11, 12, 14):
        assert by_id[s].status == PRESENT and not by_id[s].features.get("peer_outlier")


def test_peer_check_needs_min_group(tmp_path):
    p = make_scene(tmp_path, missing=())
    parts, render, photo, st = load_scene(p)
    cx, cy = BOLTS[13]
    cv2.fillPoly(photo, [hexagon(cx + 4, cy + 3, R + 2, rot=13 * 7)], (185, 185, 185))
    cfg = Config()
    cfg.peer_protect_outline = 1.0
    cfg.peer_min_group = 5  # only 4 bolts -> no peer check
    results, _, _, _ = inspect_photo(render, photo, st, parts, cfg)
    assert all(r.status == PRESENT and "peer_z" not in r.features for r in results)


# --------------------------------------------------------------------------- #
# check command, per-photo errors, exit codes
# --------------------------------------------------------------------------- #
def _check_args(p, out, *photos):
    return ["check", "--render", str(p["render"]), "--mask", str(p["mask"]), "--labels", str(p["labels"]),
            "--photo", *[str(x) for x in photos], "--out", str(out), "--quiet"]


def test_cli_check(tmp_path):
    p = make_scene(tmp_path, missing=(13,))
    out = tmp_path / "out dir"  # space in the path, as on Windows desktops
    assert main(_check_args(p, out, p["photo"]) + ["--fail-on-missing"]) == 2
    assert main(_check_args(p, out, p["photo"])) == 0
    js = json.loads((out / "FG_00__BG_00.json").read_text(encoding="utf-8"))
    assert js["missing"] == ["Bolts_M10_3"]
    assert (out / "FG_00__BG_00__overlay.jpg").exists()
    assert (out / "FG_00__BG_00__evidence.jpg").exists()
    assert (out / "summary.csv").read_text(encoding="utf-8").count("\n") == 5  # header + 4 bolts (the box is not checked)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "BG_00.png" in page and "FAIL" in page and "Bolts_M10_3" in page


def test_cli_check_bad_photo_does_not_abort(tmp_path, capsys):
    p = make_scene(tmp_path, missing=(13,))
    bad = tmp_path / "BG_00_broken.png"
    bad.write_bytes(b"not an image")
    out = tmp_path / "out"
    assert main(_check_args(p, out, bad, p["photo"])) == 0
    assert "BG_00_broken.png" in capsys.readouterr().out
    assert json.loads((out / "FG_00__BG_00.json").read_text())["missing"] == ["Bolts_M10_3"]
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "ERROR" in page and "BG_00_broken.png" in page
    # only bad photos -> exit 1
    assert main(_check_args(p, tmp_path / "out2", bad)) == 1


def test_cli_batch_nothing_succeeded(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    p = make_scene(data)
    p["photo"].write_bytes(b"broken")
    assert main(["batch", str(data), "--out", str(tmp_path / "out"), "--quiet"]) == 1
    assert (tmp_path / "out" / "index.html").exists()


def test_cli_batch_bad_case_keeps_going(tmp_path):
    good, bad = tmp_path / "data" / "a_good", tmp_path / "data" / "b_bad"
    good.mkdir(parents=True)
    bad.mkdir(parents=True)
    make_scene(good, missing=(12,))
    pb = make_scene(bad)
    pb["labels"].write_text("{}")  # no StencilValue entries -> whole case fails
    out = tmp_path / "out"
    assert main(["batch", str(tmp_path / "data"), "--out", str(out), "--quiet"]) == 0
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "a_good/FG_00" in page and "b_bad/FG_00" in page and "ERROR" in page


def test_cli_reports_cv2_and_config_errors(tmp_path, capsys):
    p = make_scene(tmp_path)
    cfg = tmp_path / "c.json"
    cfg.write_text('{"present_threshold": 0.3, "missing_threshold": 0.6}')
    assert main(_check_args(p, tmp_path / "o", p["photo"]) + ["--config", str(cfg)]) == 1
    assert "missing_threshold" in capsys.readouterr().err


def test_mask_info_command(tmp_path, capsys):
    p = make_scene(tmp_path)
    assert main(["mask-info", "--mask", str(p["mask"]), "--labels", str(p["labels"])]) == 0
    txt = capsys.readouterr().out
    assert "ids read from: B" in txt and "100%" in txt and "Bolts_M10_4" in txt


# --------------------------------------------------------------------------- #
# dataset discovery
# --------------------------------------------------------------------------- #
def test_discover_cases(tmp_path):
    root = tmp_path / "AI_sample_CAD"
    root.mkdir()
    make_scene(root)
    cv2.imwrite(str(root / "BG_00_TestImage.png"), np.zeros((10, 10, 3), np.uint8))
    (root / "BG_00_notes.txt").write_text("not a photo")
    sub = root / "TestCase2"
    sub.mkdir()
    make_scene(sub)
    incomplete = root / "NoMask"
    incomplete.mkdir()
    cv2.imwrite(str(incomplete / "FG_00.png"), np.zeros((10, 10, 3), np.uint8))
    cv2.imwrite(str(incomplete / "BG_00.png"), np.zeros((10, 10, 3), np.uint8))
    (incomplete / "0000.json").write_text("{}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cases = discover_cases(root)
    assert any("NoMask" in str(x.message) and "mask" in str(x.message) for x in w)
    by_name = {c.name: c for c in cases}
    assert set(by_name) == {"AI_sample_CAD/FG_00", "TestCase2/FG_00"}
    c1 = by_name["AI_sample_CAD/FG_00"]
    assert [x.name for x in c1.photos] == ["BG_00.png", "BG_00_TestImage.png"]
    assert c1.mask.name == "Mask_00_00.bmp" and c1.labels.name == "0000.json"
    assert [x.name for x in by_name["TestCase2/FG_00"].photos] == ["BG_00.png"]


# --------------------------------------------------------------------------- #
# masks with ids > 255
# --------------------------------------------------------------------------- #
def test_mask_ids_above_255_bmp32(tmp_path):
    ids = np.zeros((40, 60), np.uint32)
    ids[5:15, 5:15] = 2
    ids[5:15, 20:30] = 300
    ids[20:30, 5:15] = 1000
    ids[20:30, 20:30] = 70000
    write_bmp32(tmp_path / "m.bmp", ids)
    st = load_stencil(tmp_path / "m.bmp", {2, 300, 1000, 70000})
    assert st.dtype == np.int32
    assert np.array_equal(st, ids.astype(np.int32))


def test_mask_ids_above_255_dense_json(tmp_path):
    # JSON holds every id 1..400, so the low byte alone would also "match" 100%;
    # the B+G packing must still win because it explains more distinct ids.
    ids = np.zeros((30, 120), np.uint16)
    for i, v in enumerate((3, 44, 256 + 44, 300, 399)):
        ids[5:25, 5 + i * 22:20 + i * 22] = v
    bgr = np.dstack([(ids & 255).astype(np.uint8), (ids >> 8).astype(np.uint8), np.zeros_like(ids, np.uint8)])
    st, info = decode_stencil(bgr, set(range(1, 401)))
    assert info["encoding"] == "B+G<<8"
    assert st.dtype == np.uint16 and np.array_equal(st, ids)


def test_replicated_ids_still_use_single_channel(tmp_path):
    p = make_scene(tmp_path)
    raw = cv2.imread(str(p["mask"]), cv2.IMREAD_UNCHANGED)
    st, info = decode_stencil(raw, {2, 11, 12, 13, 14})
    assert info["encoding"] == "B" and st.dtype == np.uint8


def test_pipeline_with_ids_above_255(tmp_path):
    p = make_scene(tmp_path, missing=(12,))
    st8 = cv2.imread(str(p["mask"]), cv2.IMREAD_UNCHANGED)[:, :, 0]
    remap = {2: 2, 11: 300, 12: 301, 13: 302, 14: 303}
    ids = np.zeros(st8.shape, np.uint32)
    for old, new in remap.items():
        ids[st8 == old] = new
    write_bmp32(p["mask"], ids)
    labels = json.loads(p["labels"].read_text())
    for e in labels["0000_00.bmp"]:
        e["StencilValue"] = remap[e["StencilValue"]]
    p["labels"].write_text(json.dumps(labels))
    out = tmp_path / "out"
    assert main(_check_args(p, out, p["photo"])) == 0
    js = json.loads((out / "FG_00__BG_00.json").read_text())
    assert js["missing"] == ["Bolts_M10_2"]
    assert {q["stencil"] for q in js["parts"]} == {300, 301, 302, 303}


# --------------------------------------------------------------------------- #
# config validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("change, msg", [
    ({"missing_threshold": 0.6, "present_threshold": 0.5}, "missing_threshold"),
    ({"missing_threshold": -0.1}, "missing_threshold"),
    ({"present_threshold": 1.2}, "present_threshold"),
    ({"global_align_motion": "homography"}, "global_align_motion"),
    ({"w_outline": -0.5}, "w_outline"),
    ({"w_struct": "a lot"}, "w_struct"),
    ({"struct_norm": 0}, "struct_norm"),
])
def test_config_validation(tmp_path, change, msg):
    c = tmp_path / "c.json"
    c.write_text(json.dumps(change))
    with pytest.raises(ValueError, match=msg):
        Config.load(c)


def test_config_valid_edge_values(tmp_path):
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"missing_threshold": 0.5, "present_threshold": 0.5, "w_struct": 0,
                             "global_align_motion": "affine"}))
    cfg = Config.load(c)
    assert cfg.present_threshold == 0.5 and cfg.global_align_motion == "affine"
    Config().validate()  # defaults are valid


# --------------------------------------------------------------------------- #
# one-pass part geometry
# --------------------------------------------------------------------------- #
def test_part_stats_matches_bruteforce():
    rng = np.random.default_rng(1)
    st = np.zeros((120, 160), np.uint16)
    for v in (1, 7, 300, 4000):
        for _ in range(3):
            x, y = rng.integers(0, 150), rng.integers(0, 110)
            st[y:y + rng.integers(1, 10), x:x + rng.integers(1, 10)] = v
    stats = part_stats(st)
    assert set(stats) == set(np.unique(st).tolist()) - {0}
    for v, g in stats.items():
        ys, xs = np.nonzero(st == v)
        assert g.area == ys.size
        assert (g.x0, g.y0, g.x1, g.y1) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert part_stats(np.zeros((5, 5), np.uint8)) == {}


# --------------------------------------------------------------------------- #
# evidence sheet
# --------------------------------------------------------------------------- #
def _red_bbox(tile_img):
    red = (tile_img[:, :, 2] > 200) & (tile_img[:, :, 1] < 80) & (tile_img[:, :, 0] < 80)
    ys, xs = np.nonzero(red)
    return xs.min(), ys.min(), xs.max(), ys.max()


def test_draw_evidence_border_part_uses_shift():
    H_, W_ = 120, 120
    render = np.zeros((H_, W_, 3), np.uint8)
    photo = np.zeros((H_, W_, 3), np.uint8)
    st = np.zeros((H_, W_), np.uint8)
    st[2:33, 2:33] = 5                        # part touching the top-left corner
    r = PartResult(5, "Bolt_1", "bolt", MISSING, 0.1, 961, [8, 6, 31, 31], [6, 4], {})
    tile = 57                                  # photo crop is 57 x 55 -> drawn at scale 1
    ev = draw_evidence(photo, render, st, [r], tile=tile)
    assert ev is not None
    row = ev[30:30 + tile]                     # below the 30 px header
    x0, y0, x1, y1 = _red_bbox(row[:, tile:2 * tile])
    # photo crop starts at (0, 0) and is letterboxed by 1 px vertically; contour at part + shift
    assert abs(x0 - 8) <= 1 and abs(y0 - (6 + 1)) <= 1, (x0, y0)
    assert abs(x1 - 38) <= 1 and abs(y1 - (36 + 1)) <= 1, (x1, y1)


def test_draw_evidence_empty_crop_skipped():
    img = np.zeros((50, 50, 3), np.uint8)
    st = np.zeros((50, 50), np.uint8)
    r = PartResult(5, "Bolt_1", "bolt", MISSING, 0.1, 10, [500, 500, 10, 10], [0, 0], {})
    assert draw_evidence(img, img, st, [r]) is None


# --------------------------------------------------------------------------- #
# HTML index
# --------------------------------------------------------------------------- #
def test_html_index(tmp_path):
    entries = [
        PhotoEntry("AI_sample_CAD/FG_00", "BG_00.png", "OK", {PRESENT: 20, MISSING: 0, UNCERTAIN: 0, "NOT_VISIBLE": 1},
                   "a b__overlay.jpg", None, "a b.json", [], "QUJD"),
        PhotoEntry("AI_sample_CAD/FG_00", "BG_00_TestImage.png", "FAIL", {PRESENT: 18, MISSING: 2, UNCERTAIN: 0},
                   "t__overlay.jpg", "t__evidence.jpg", "t.json",
                   [(MISSING, 15, "Bolt <b>&</b>", 0.07, False), (MISSING, 16, "Washer_1", 0.1, True)], "QUJD"),
        PhotoEntry("TestCase2/FG_00", "BG_00.png", "ERROR", error="OSError: Could not read image"),
    ]
    path = tmp_path / "index.html"
    write_index(path, entries, "cadcheck <test>")
    page = path.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    # self-contained: no external stylesheets, scripts, fonts or CDNs
    assert not re.search(r"https?://|<link|<script\s+src|@import", page)
    for flag in ("ALL", "FAIL", "CHECK", "OK", "ERROR"):
        assert f'data-f="{flag}"' in page
    assert page.count('class="card ') == 3
    assert 'href="a%20b__overlay.jpg"' in page and 'href="t__evidence.jpg"' in page and 'href="t.json"' in page
    assert 'src="data:image/jpeg;base64,QUJD"' in page
    assert "Bolt &lt;b&gt;&amp;&lt;/b&gt;" in page and "<b>&</b>" not in page
    assert "cadcheck &lt;test&gt;" in page
    assert "(peer outlier)" in page and "Could not read image" in page
    # FAIL is listed before OK
    assert page.index("BG_00_TestImage.png") < page.index("a%20b__overlay.jpg")


# --------------------------------------------------------------------------- #
# added after the first real-data run
# --------------------------------------------------------------------------- #
def test_mask_ids_in_red_channel_only(tmp_path):
    # the real AI_sample_CAD masks: 32-bit BMP, id in R, B = G = 0
    ids = np.zeros((40, 60), np.uint32)
    ids[5:15, 5:15] = 2
    ids[20:30, 20:30] = 25
    write_bmp32(tmp_path / "m.bmp", ids << 16)  # byte 2 of each pixel = R
    raw = cv2.imread(str(tmp_path / "m.bmp"), cv2.IMREAD_UNCHANGED)
    st, info = decode_stencil(raw, {2, 25, 26})
    assert info["encoding"] == "R" and info["match"] == 1.0
    assert np.array_equal(st, ids.astype(np.uint8))


def _peer_result(sv, area, vec, outline=0.6):
    return PartResult(sv, f"Bolt_{sv}", "bolt", PRESENT, 0.6, area, [0, 0, 10, 10], [0, 0],
                      {"peer_vec": vec, "outline_recall": outline})


def test_peer_check_skips_parts_seen_at_another_size():
    from cadcheck.inspect import _peer_check
    heads = [_peer_result(sv, 20000 + 1000 * sv, [14.0 + sv % 2, 0.5, 30.0]) for sv in range(1, 6)]
    sliver = _peer_result(9, 3000, [-55.0, -0.9, 10.0])  # same part type seen edge-on: looks nothing like the heads
    _peer_check(heads + [sliver], Config())
    assert sliver.status == PRESENT and "peer_z" not in sliver.features
    assert "visible area" in sliver.features["peer_skipped"]
    assert all("peer_z" in h.features and h.status == PRESENT for h in heads)
    cfg = Config()
    cfg.peer_area_ratio = 100.0  # old behaviour: the sliver is compared and downgraded
    sliver2 = _peer_result(9, 3000, [-55.0, -0.9, 10.0])
    _peer_check([_peer_result(sv, 20000, [14.0, 0.5, 30.0]) for sv in range(1, 6)] + [sliver2], cfg)
    assert sliver2.status == UNCERTAIN and sliver2.features["peer_outlier"]


def _rotated_head_scene(tmp, turn):
    """Like make_scene, but the real bolt heads are turned by `turn` degrees vs the CAD model."""
    p = make_scene(tmp, missing=(14,))
    photo = np.full((H, W, 3), 128, np.uint8)
    cv2.rectangle(photo, (100, 100), (1100, 800), (100, 100, 100), -1)
    for sv, (cx, cy) in BOLTS.items():
        if sv == 14:
            cv2.circle(photo, (cx + 3, cy - 2), int(R * 0.55), (70, 70, 70), -1)
            continue
        hp = hexagon(cx + 4, cy + 3, R, rot=sv * 7 + turn)
        cv2.fillPoly(photo, [hp], (185, 185, 185))
        cv2.polylines(photo, [hp], True, (60, 60, 60), 2)
    cv2.imwrite(str(p["photo"]), photo)
    return p


def test_outline_rotation_search(tmp_path):
    p = _rotated_head_scene(tmp_path, turn=25)
    parts, render, photo, st = load_scene(p)
    plain, _, _, _ = inspect_photo(render, photo, st, parts, Config())
    cfg = Config()
    cfg.outline_rotation_deg = 30
    rot, _, _, _ = inspect_photo(render, photo, st, parts, cfg)
    a, b = {r.stencil: r for r in plain}, {r.stencil: r for r in rot}
    for sv in (11, 12, 13):
        assert b[sv].features["outline_recall"] > a[sv].features["outline_recall"] + 0.1, (a[sv], b[sv])
        assert b[sv].features["outline_recall"] > 0.9 and abs(b[sv].features["outline_rotation"]) in (25, 30, 20)
        assert b[sv].status == PRESENT
    assert b[14].status == MISSING  # an empty hole stays missing
    assert all(r.features["outline_rotation"] == 0 for r in plain)


def test_outline_rotation_skips_non_compact_shapes():
    from cadcheck.inspect import _is_compact
    disc = np.zeros((100, 100), np.uint8)
    cv2.circle(disc, (50, 50), 40, 1, -1)
    sliver = np.zeros((100, 100), np.uint8)
    sliver[10:90, 45:55] = 1
    assert _is_compact(disc) and not _is_compact(sliver)


@pytest.mark.parametrize("change", [{"outline_rotation_deg": -5}, {"outline_rotation_step_deg": 0}, {"peer_area_ratio": 0.5}])
def test_config_validation_new_keys(tmp_path, change):
    c = tmp_path / "c.json"
    c.write_text(json.dumps(change))
    with pytest.raises(ValueError, match=next(iter(change))):
        Config.load(c)


# --------------------------------------------------------------------------- #
# reference-photo mode
# --------------------------------------------------------------------------- #
def scribble(photo, sv, seed=3):
    """Scribble over a bolt head with a marker: the hex outline stays intact."""
    out = photo.copy()
    rng = np.random.default_rng(seed)
    cx, cy = BOLTS[sv]
    pts = (rng.uniform(-0.6, 0.6, (12, 2)) * R + (cx + 4, cy + 3)).astype(np.int32)
    cv2.polylines(out, [pts], False, (35, 35, 35), 5, cv2.LINE_AA)
    return out


def reshoot(img, seed=0):
    """Same camera, a moment later: sub-pixel shift, exposure change, noise, JPEG."""
    m = np.float32([[1, 0, 0.6], [0, 1, -0.4]])
    x = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    x = x * 0.88 + 10 + np.random.default_rng(seed).normal(0, 3.0, x.shape)
    ok, buf = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def test_reference_flags_scribbled_bolt(tmp_path):
    p = make_scene(tmp_path, missing=())
    parts, render, ref, st = load_scene(p)
    test = scribble(ref, 13)
    # on its own the scribbled head still matches the CAD outline
    plain, _, _, _ = inspect_photo(render, test, st, parts, Config())
    assert {r.stencil: r.status for r in plain}[13] == PRESENT
    results, info, _, _ = inspect_photo(render, test, st, parts, Config(), reference=ref)
    by_id = {r.stencil: r for r in results}
    assert info["reference"]["applied"] and info["reference"]["parts_compared"] == 4
    assert by_id[13].status in (UNCERTAIN, MISSING) and by_id[13].features["ref_flag"] is True
    assert by_id[13].features["ref_similarity"] < Config().ref_threshold
    for sv in (11, 12, 14):
        assert by_id[sv].status == PRESENT and not by_id[sv].features.get("ref_flag")
        assert by_id[sv].features["ref_similarity"] > 0.95


def test_reference_tolerates_reshoot_noise(tmp_path):
    p = make_scene(tmp_path, missing=(14,))
    parts, render, ref, st = load_scene(p)
    results, info, _, _ = inspect_photo(render, reshoot(ref), st, parts, Config(), reference=ref)
    by_id = {r.stencil: r for r in results}
    assert info["reference"]["applied"]
    for sv in (11, 12, 13):
        assert by_id[sv].status == PRESENT and by_id[sv].features["ref_similarity"] > Config().ref_threshold + 0.1
    assert by_id[14].status == MISSING   # same empty hole in both photos: the reference never promotes


def test_reference_scribble_survives_reshoot_and_shift(tmp_path):
    p = make_scene(tmp_path, missing=())
    parts, render, ref, st = load_scene(p)
    test = shift_image(reshoot(scribble(ref, 12)), 7, 5)   # camera nudged by a few pixels
    results, info, _, _ = inspect_photo(render, test, st, parts, Config(), reference=ref)
    by_id = {r.stencil: r for r in results}
    assert info["reference"]["applied"]
    assert by_id[12].features.get("ref_flag") and by_id[12].status != PRESENT
    assert all(by_id[sv].status == PRESENT for sv in (11, 13, 14))


def test_reference_that_does_not_fit_is_not_used(tmp_path):
    p = make_scene(tmp_path, missing=())
    parts, render, photo, st = load_scene(p)
    wrong = np.full_like(photo, 128)
    cv2.rectangle(wrong, (100, 100), (1100, 800), (100, 100, 100), -1)   # same plate, no bolts at all
    results, info, _, _ = inspect_photo(render, photo, st, parts, Config(), reference=wrong)
    assert info["reference"]["applied"] is False and "reference" in info["reference"]["reason"]
    assert all(r.status == PRESENT and not r.features.get("ref_flag") for r in results)


def test_cli_check_reference(tmp_path):
    p = make_scene(tmp_path, missing=())
    bad = tmp_path / "BG_00_scribble.png"
    cv2.imwrite(str(bad), scribble(cv2.imread(str(p["photo"])), 11))
    out = tmp_path / "out"
    args = _check_args(p, out, p["photo"], bad) + ["--reference", str(p["photo"])]
    assert main(args) == 0
    ref_js = json.loads((out / "FG_00__BG_00.json").read_text(encoding="utf-8"))
    assert ref_js["run_info"]["reference"] == {"applied": False, "reason": "this is the reference photo",
                                                "photo": "BG_00.png"}
    js = json.loads((out / "FG_00__BG_00_scribble.json").read_text(encoding="utf-8"))
    assert js["run_info"]["reference"]["applied"] and js["uncertain"] + js["missing"] == ["Bolts_M10_1"]
    rows = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert "ref_similarity" in rows[0] and "ref_flag" in rows[0]
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "(differs from reference)" in page
    assert (out / "FG_00__BG_00_scribble__evidence.jpg").exists()
    # a missing --reference file is an input error for the whole case
    assert main(_check_args(p, out, p["photo"]) + ["--reference", str(tmp_path / "nope.png")]) == 1


def test_cli_batch_reference_from_config(tmp_path, capsys):
    a, b = tmp_path / "data" / "a", tmp_path / "data" / "b"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    pa = make_scene(a, missing=())
    cv2.imwrite(str(a / "BG_00_scribble.png"), scribble(cv2.imread(str(pa["photo"])), 14))
    pb = make_scene(b, missing=())
    pb["photo"].rename(b / "BG_00_only.png")      # no BG_00.png here: runs without a reference
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"reference_photo": "BG_00.png"}))
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="reference photo 'BG_00.png' not found"):
        assert main(["batch", str(tmp_path / "data"), "--out", str(out), "--config", str(cfg)]) == 0
    printed = capsys.readouterr().out
    assert "ref-differs" in printed and "ref BG_00.png not used: this is the reference photo" in printed
    js = json.loads((out / "a__FG_00__BG_00_scribble.json").read_text(encoding="utf-8"))
    flagged = [q["stencil"] for q in js["parts"] if q["features"].get("ref_flag")]
    assert flagged == [14]
    assert "reference" not in json.loads((out / "b__FG_00__BG_00_only.json").read_text(encoding="utf-8"))["run_info"]


@pytest.mark.parametrize("change", [{"ref_threshold": 1.5}, {"ref_threshold": True}, {"reference_photo": 5}])
def test_config_validation_reference_keys(tmp_path, change):
    c = tmp_path / "c.json"
    c.write_text(json.dumps(change))
    with pytest.raises(ValueError, match=next(iter(change))):
        Config.load(c)
