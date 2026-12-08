"""Loading renders, photos, stencil masks and part-label JSON files."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Part labels
# --------------------------------------------------------------------------- #
@dataclass
class Part:
    stencil: int
    name: str
    category: str  # bolt | nut | washer | structure | other


# Order matters: first match wins.
_CATEGORY_RULES = [
    ("washer", re.compile(r"washer", re.I)),
    # The CAD library behind AI_sample_CAD case 1 exports its hex-head bolts as
    # "hex nut style 1 gradeab_iso-7_BRep_1.0xx": the mask shows hex heads on the
    # front plate and a threaded shank (BRep_1.028) whose real nut is "M8_nuts_3".
    ("bolt", re.compile(r"hex nut style \d+ grade\w*_iso-\d+_brep", re.I)),
    ("bolt", re.compile(r"bolt|screw|stud", re.I)),
    ("nut", re.compile(r"nut", re.I)),
    ("structure", re.compile(r"box|cover|plate|frame|bracket|panel|base|housing", re.I)),
]


def categorise(name: str, overrides: dict[str, str] | None = None) -> str:
    """Map a CAD part name to a category. `overrides` maps regex -> category."""
    if overrides:
        for pattern, cat in overrides.items():
            if re.search(pattern, name, re.I):
                return cat
    for cat, rx in _CATEGORY_RULES:
        if rx.search(name):
            return cat
    return "other"


def load_labels(path: str | Path, overrides: dict[str, str] | None = None) -> dict[int, Part]:
    """Read a stencil JSON such as::

        {"Mask_00_00.bmp": [{"NodeId": 0, "Name": "box", "StencilValue": 2}, ...]}

    The top-level key (mask file name) is ignored, so a mismatch between the key
    and the real mask file name does not matter. If the file has several keys,
    all entries are merged.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    entries = []
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                entries.extend(v)
    parts: dict[int, Part] = {}
    for e in entries:
        try:
            sv = int(e["StencilValue"])
        except (KeyError, TypeError, ValueError):
            continue
        name = str(e.get("Name", f"part_{sv}"))
        parts[sv] = Part(sv, name, categorise(name, overrides))
    if not parts:
        raise ValueError(f"No StencilValue entries found in {path}")
    return parts


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def read_image(path: str | Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    """cv2.imread that also works with non-ASCII Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise OSError(f"Could not read image: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray, quality: int = 90) -> None:
    path = Path(path)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def resize_nearest(stencil: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of an id image to (h, w); also works for int32 ids."""
    h, w = shape[:2]
    if stencil.shape[:2] == (h, w):
        return stencil
    if stencil.dtype in (np.uint8, np.uint16):
        return cv2.resize(stencil, (w, h), interpolation=cv2.INTER_NEAREST)
    # float32 holds integers exactly up to 2**24
    out = cv2.resize(stencil.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    return out.astype(stencil.dtype)


def _compact(ids: np.ndarray) -> np.ndarray:
    m = int(ids.max()) if ids.size else 0
    if m < 256:
        return ids.astype(np.uint8)
    if m < 65536:
        return ids.astype(np.uint16)
    return ids.astype(np.int32)


def _stencil_candidates(raw: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Ways a mask file can hold the ids, simplest first.

    A 32-bit stencil written as BMP is stored little-endian, so OpenCV returns
    B = low byte, G = byte 1, R = byte 2 (the 4th byte is dropped or is alpha).
    Ids <= 255 therefore sit in one channel; larger ids span B+G(+R).
    """
    if raw.ndim == 2:
        return [("single", raw)]
    n = raw.shape[2]
    names = "BGRA"
    cands: list[tuple[str, np.ndarray]] = [(names[i], raw[:, :, i]) for i in range(n)]
    if raw.dtype == np.uint8 and n >= 2:
        b, g = raw[:, :, 0].astype(np.int64), raw[:, :, 1].astype(np.int64)
        cands.append(("B+G<<8", b | (g << 8)))
        if n >= 3:
            r = raw[:, :, 2].astype(np.int64)
            cands.append(("B+G<<8+R<<16", b | (g << 8) | (r << 16)))
            cands.append(("R+G<<8", r | (g << 8)))  # exporters that write RGB instead of BGR
    return cands


def decode_stencil(raw: np.ndarray, known_values: set[int]) -> tuple[np.ndarray, dict]:
    """Pick the channel / byte packing / scale whose ids best match the JSON.

    Returns (2-D id image, info). info has the chosen ``encoding``, ``divisor``,
    ``match`` (share of mask ids found in the JSON) and the id lists.
    """
    best = None  # (score, name, arr, div)
    for name, ch in _stencil_candidates(raw):
        vals = np.unique(ch)
        vals = vals[vals > 0]
        if vals.size == 0:
            continue
        # constant channels (e.g. alpha = 255 everywhere) are useless
        if vals.size == 1 and (ch > 0).mean() > 0.99:
            continue
        for div in _candidate_divisors(vals):
            if div > 1 and np.any(vals % div):
                continue
            scaled = set((vals // div).tolist())
            n_match = len(scaled & known_values)
            # rank by share of ids that match, then by how many distinct ids match
            # (so B+G beats B alone when the JSON also holds low-byte-looking ids);
            # ties keep the simpler, earlier candidate
            key = (n_match / max(len(scaled), 1), n_match)
            if best is None or key > best[0]:
                best = (key, name, ch, div)
    if best is None:
        raise ValueError("mask is empty (no non-zero pixels)")
    (score, _), name, arr, div = best
    ids = arr // div if div > 1 else arr
    stencil = _compact(np.asarray(ids))
    found = set(np.unique(stencil).tolist()) - {0}
    info = {
        "encoding": name, "divisor": div, "match": round(score, 3),
        "ids_in_mask": sorted(found),
        "ids_not_in_json": sorted(found - known_values),
        "json_ids_not_in_mask": sorted(known_values - found),
        "raw_shape": list(raw.shape), "raw_dtype": str(raw.dtype),
    }
    return stencil, info


def load_stencil(path: str | Path, known_values: set[int], shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load a stencil mask and return a 2-D array of stencil ids (uint8/uint16/int32).

    Handles 8/16/24/32-bit BMP or PNG, ids replicated in every channel, ids
    packed across several 8-bit channels (ids > 255), and ids scaled by a
    constant (e.g. id*8 to make the mask visible).
    """
    raw = read_image(path, cv2.IMREAD_UNCHANGED)
    try:
        stencil, info = decode_stencil(raw, set(known_values))
    except ValueError as e:
        raise ValueError(f"Mask {path}: {e}") from None
    if info["match"] < 0.5:
        warnings.warn(
            f"Mask {Path(path).name}: only {info['match']:.0%} of its values match the JSON "
            "stencil values - check that mask and JSON belong together.", stacklevel=2,
        )
    if shape is not None:
        stencil = resize_nearest(stencil, shape)
    return stencil


def _candidate_divisors(vals: np.ndarray) -> list[int]:
    divs = [1]
    g = int(np.gcd.reduce(vals.astype(np.int64)))
    if g > 1:
        divs.append(g)
    return divs


@dataclass
class Case:
    """One CAD view: render + stencil + labels, and the photos to check."""
    name: str
    render: Path
    mask: Path
    labels: Path
    photos: list[Path]


def discover_cases(folder: str | Path) -> list[Case]:
    """Find cases in a folder laid out like the AI_sample_CAD dataset.

    For every ``FG_XX.png`` it pairs ``Mask_XX*.bmp|png``, a ``*.json`` and all
    ``BG_XX*.png|jpg`` photos. Sub-folders are searched recursively.
    """
    folder = Path(folder)
    cases: list[Case] = []
    for fg in sorted(folder.rglob("FG_*")):
        if fg.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            continue
        d = fg.parent
        idx = fg.stem[3:]  # "00"
        masks = sorted(p for p in d.glob(f"Mask_{idx}*") if p.suffix.lower() in (".bmp", ".png", ".tif", ".tiff"))
        jsons = sorted(d.glob("*.json"))
        photos = sorted(
            p for p in d.glob(f"BG_{idx}*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        )
        if not masks or not jsons or not photos:
            missing = [n for n, v in (("mask", masks), ("json", jsons), ("photo", photos)) if not v]
            warnings.warn(f"Skipping {fg}: no {', '.join(missing)} found next to it", stacklevel=2)
            continue
        rel = d.relative_to(folder) if d != folder else Path(folder.name)
        cases.append(Case(f"{rel}/FG_{idx}".replace("\\", "/"), fg, masks[0], jsons[0], photos))
    return cases
