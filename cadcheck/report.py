"""Overlay images, evidence sheets, JSON and CSV reports."""

from __future__ import annotations

import base64
import csv
import html
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from . import __version__
from .inspect import MISSING, PRESENT, UNCERTAIN, PartResult

COLOURS = {  # BGR
    PRESENT: (60, 200, 60),
    MISSING: (40, 40, 235),
    UNCERTAIN: (0, 170, 255),
}
CSV_FIELDS = [
    "case", "photo", "stencil", "name", "category", "status", "score",
    "outline_recall", "edge_recall", "struct", "peer_z", "peer_outlier", "ref_similarity", "ref_flag",
    "area_px", "x", "y", "w", "h", "dx", "dy",
]


def summarise(results: list[PartResult]) -> dict:
    out = {PRESENT: 0, MISSING: 0, UNCERTAIN: 0, "NOT_VISIBLE": 0}
    for r in results:
        out[r.status] = out.get(r.status, 0) + 1
    return out


def flag_tags(r: PartResult) -> str:
    """Why a part was moved down a level: 'peer', 'ref', 'peer ref' or ''."""
    return " ".join(t for t, k in (("peer", "peer_outlier"), ("ref", "ref_flag")) if r.features.get(k))


def _put_label(img, text, org, scale, colour, thick, used=None):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - tw - 4))
    y = max(th + 4, min(y, img.shape[0] - 4))
    if used is not None:  # move up until it does not overlap an earlier label
        step = th + base + 6
        for _ in range(20):
            box = (x - 2, y - th - 4, x + tw + 2, y + base)
            if not any(box[0] < u[2] and u[0] < box[2] and box[1] < u[3] and u[1] < box[3] for u in used):
                break
            y -= step
            if y < th + 4:
                y += 40 * step
        used.append((x - 2, y - th - 4, x + tw + 2, y + base))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def _part_contours(stencil: np.ndarray, r: PartResult, approx=cv2.CHAIN_APPROX_SIMPLE) -> list:
    """Outline of part r in photo coordinates (local shift applied), found
    from a crop around its bounding box instead of the full image."""
    x, y, w, h = r.bbox
    dx, dy = r.shift
    x0, y0 = max(0, x - dx), max(0, y - dy)   # bbox in stencil coordinates
    x1, y1 = min(stencil.shape[1], x - dx + w), min(stencil.shape[0], y - dy + h)
    if x1 <= x0 or y1 <= y0:
        return []
    m = (stencil[y0:y1, x0:x1] == r.stencil).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, approx, offset=(int(x0 + dx), int(y0 + dy)))
    return list(cnts)


def draw_overlay(photo: np.ndarray, stencil: np.ndarray, results: list[PartResult], title: str, max_width: int) -> np.ndarray:
    img = photo[:, :, :3].copy()
    H, W = img.shape[:2]
    if stencil.shape[:2] != (H, W):
        raise ValueError("draw_overlay: stencil and photo sizes differ")
    unit = max(W, H) / 1500.0
    thick = max(2, int(round(2 * unit)))
    fscale = 0.5 * unit
    fthick = max(1, int(round(unit)))

    # translucent fill for problems, outline for everything
    fill = img.copy()
    for r in results:
        if r.status not in COLOURS:
            continue
        cnts = _part_contours(stencil, r, cv2.CHAIN_APPROX_SIMPLE)
        col = COLOURS[r.status]
        if r.status != PRESENT:
            cv2.drawContours(fill, cnts, -1, col, -1)
        cv2.drawContours(img, cnts, -1, col, thick, cv2.LINE_AA)
    img = cv2.addWeighted(fill, 0.35, img, 0.65, 0)

    # labels for problems (present parts get only their stencil id)
    used: list = []
    for r in sorted(results, key=lambda r: r.status == PRESENT):
        if r.status not in COLOURS:
            continue
        x, y, w, h = r.bbox
        if r.status == PRESENT:
            _put_label(img, str(r.stencil), (x, y - 4), fscale * 0.8, COLOURS[PRESENT], fthick, used)
        else:
            why = f" {flag_tags(r)}" if flag_tags(r) else ""
            _put_label(img, f"{r.status}: {r.name} ({r.score:.2f}{why})", (x, y - 6), fscale, COLOURS[r.status], fthick, used)

    # banner
    s = summarise(results)
    banner_h = int(48 * unit)
    banner = np.full((banner_h, W, 3), 30, np.uint8)
    text = f"{title}   MISSING {s[MISSING]}   UNCERTAIN {s[UNCERTAIN]}   PRESENT {s[PRESENT]}"
    col = COLOURS[MISSING] if s[MISSING] else (COLOURS[UNCERTAIN] if s[UNCERTAIN] else COLOURS[PRESENT])
    cv2.putText(banner, text, (int(12 * unit), int(banner_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                0.75 * unit, col, max(1, int(round(1.5 * unit))), cv2.LINE_AA)
    img = np.vstack([banner, img])

    if max_width and img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, int(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return img


def _fit_tile(img: np.ndarray, tile: int) -> np.ndarray:
    """Scale into a tile x tile square keeping the aspect ratio (dark letterbox)."""
    h, w = img.shape[:2]
    f = tile / max(h, w)
    nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    out = np.full((tile, tile, 3), 30, np.uint8)
    y0, x0 = (tile - nh) // 2, (tile - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def draw_evidence(photo: np.ndarray, render: np.ndarray, stencil: np.ndarray, results: list[PartResult], tile: int = 220):
    """Side-by-side render | photo crops for every MISSING / UNCERTAIN part."""
    rows = []
    RH, RW = render.shape[:2]
    PH, PW = photo.shape[:2]
    for r in results:
        if r.status not in (MISSING, UNCERTAIN):
            continue
        x, y, w, h = r.bbox            # in photo coordinates (local shift applied)
        dx, dy = r.shift
        ox, oy = x - dx, y - dy        # same part in render / stencil coordinates
        pad = int(0.6 * max(w, h))
        rx0, ry0 = max(0, ox - pad), max(0, oy - pad)
        rx1, ry1 = min(RW, ox + w + pad), min(RH, oy + h + pad)
        px0, py0 = max(0, x - pad), max(0, y - pad)
        px1, py1 = min(PW, x + w + pad), min(PH, y + h + pad)
        # check for empty crops (part at / beyond the image border) before drawing anything
        if rx1 <= rx0 or ry1 <= ry0 or px1 <= px0 or py1 <= py0:
            continue
        rc = render[ry0:ry1, rx0:rx1, :3].copy()
        pc = photo[py0:py1, px0:px1, :3].copy()
        m = (stencil[ry0:ry1, rx0:rx1] == r.stencil).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = COLOURS[r.status]
        lw = max(2, int(round(2 * max(rc.shape[:2]) / tile)))  # ~2 px after scaling to the tile
        cv2.drawContours(rc, cnts, -1, col, lw)
        # render-crop coords -> photo-crop coords: + crop origin difference + local shift
        cv2.drawContours(pc, cnts, -1, col, lw, offset=(int(rx0 + dx - px0), int(ry0 + dy - py0)))
        rc = _fit_tile(rc, tile)
        pc = _fit_tile(pc, tile)
        label = np.full((tile, tile + 60, 3), 30, np.uint8)
        lines = [r.status, r.name[:24], f"id {r.stencil}", f"score {r.score:.2f}",
                 f"outline {r.features.get('outline_recall', 0):.2f}"]
        if r.features.get("peer_outlier"):
            lines.append(f"peer outlier z={r.features.get('peer_z')}")
        if "ref_similarity" in r.features:
            mark = "  ref: differs" if r.features.get("ref_flag") else ""
            lines.append(f"ref sim {r.features['ref_similarity']:.2f}{mark}")
        for i, t in enumerate(lines):
            cv2.putText(label, t, (8, 26 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        col if i == 0 else (230, 230, 230), 1, cv2.LINE_AA)
        rows.append(np.hstack([rc, pc, label]))
    if not rows:
        return None
    head = np.full((30, rows[0].shape[1], 3), 30, np.uint8)
    cv2.putText(head, "CAD render", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(head, "Photo", (tile + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    sep = lambda: np.full((4, rows[0].shape[1], 3), 60, np.uint8)  # noqa: E731
    out = [head]
    for r in rows:
        out += [r, sep()]
    return np.vstack(out)


def result_rows(case: str, photo: str, results: list[PartResult]) -> list[dict]:
    rows = []
    for r in results:
        f = r.features
        rows.append({
            "case": case, "photo": photo, "stencil": r.stencil, "name": r.name, "category": r.category,
            "status": r.status, "score": r.score,
            "outline_recall": f.get("outline_recall", ""), "edge_recall": f.get("edge_recall", ""),
            "struct": f.get("struct", ""), "peer_z": f.get("peer_z", ""), "peer_outlier": bool(f.get("peer_outlier", False)),
            "ref_similarity": f.get("ref_similarity", ""), "ref_flag": bool(f.get("ref_flag", False)),
            "area_px": r.area_px, "x": r.bbox[0], "y": r.bbox[1], "w": r.bbox[2], "h": r.bbox[3],
            "dx": r.shift[0], "dy": r.shift[1],
        })
    return rows


def write_json(path: Path, case: str, photo: str, results: list[PartResult], info: dict, config: dict) -> None:
    payload = {
        "case": case,
        "photo": photo,
        "summary": summarise(results),
        "missing": [r.name for r in results if r.status == MISSING],
        "uncertain": [r.name for r in results if r.status == UNCERTAIN],
        "run_info": info,
        "config": config,
        "parts": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# HTML index
# --------------------------------------------------------------------------- #
@dataclass
class PhotoEntry:
    """One photo's line in results/index.html. File names are relative to the output folder."""
    case: str
    photo: str
    flag: str                       # OK | CHECK | FAIL | ERROR
    counts: dict = field(default_factory=dict)
    overlay: str | None = None
    evidence: str | None = None
    json: str | None = None
    problems: list = field(default_factory=list)   # [(status, stencil, name, score, peer_outlier[, ref_flag])]
    thumb_b64: str | None = None    # small JPEG of the overlay, embedded in the page
    error: str | None = None


def photo_flag(s: dict) -> str:
    return "FAIL" if s.get(MISSING) else ("CHECK" if s.get(UNCERTAIN) else "OK")


def make_entry(case: str, photo: str, results: list[PartResult], overlay_img: np.ndarray | None,
               overlay: str | None, evidence: str | None, json_name: str | None, thumb_width: int = 360) -> PhotoEntry:
    s = summarise(results)
    thumb = None
    if overlay_img is not None and overlay_img.size:
        f = min(1.0, thumb_width / overlay_img.shape[1])
        small = cv2.resize(overlay_img, (max(1, int(overlay_img.shape[1] * f)), max(1, int(overlay_img.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            thumb = base64.b64encode(buf.tobytes()).decode("ascii")
    problems = [(r.status, r.stencil, r.name, r.score, bool(r.features.get("peer_outlier")),
                 bool(r.features.get("ref_flag")))
                for r in results if r.status in (MISSING, UNCERTAIN)]
    problems.sort(key=lambda p: (p[0] != MISSING, p[1]))
    return PhotoEntry(case, photo, photo_flag(s), s, overlay, evidence, json_name, problems, thumb)


_INDEX_CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#16181c;color:#e6e6e6}
header{padding:16px 24px;background:#1f2228;border-bottom:1px solid #333}
h1{font-size:20px;margin:0 0 6px}
.meta{color:#9aa0a6;font-size:13px}
.filters{margin-top:12px}
.filters button{background:#2b2f36;color:#e6e6e6;border:1px solid #444;border-radius:4px;padding:5px 12px;
  margin-right:6px;cursor:pointer;font-size:13px}
.filters button.on{background:#e6e6e6;color:#16181c}
main{padding:16px 24px;display:flex;flex-direction:column;gap:12px}
.card{display:flex;gap:16px;background:#1f2228;border:1px solid #333;border-left:6px solid #555;border-radius:6px;padding:12px}
.card.OK{border-left-color:#3cc83c}.card.CHECK{border-left-color:#ffaa00}
.card.FAIL{border-left-color:#eb2828}.card.ERROR{border-left-color:#b04cff}
.thumb img{width:360px;max-width:40vw;border-radius:4px;display:block}
.thumb .none{width:360px;max-width:40vw;height:120px;display:flex;align-items:center;justify-content:center;
  background:#2b2f36;color:#777;border-radius:4px}
.info{flex:1;min-width:0}
.title{font-size:16px;font-weight:600;word-break:break-all}
.badge{display:inline-block;font-size:12px;font-weight:700;padding:2px 8px;border-radius:3px;margin-right:8px;color:#111}
.badge.OK{background:#3cc83c}.badge.CHECK{background:#ffaa00}.badge.FAIL{background:#eb2828;color:#fff}
.badge.ERROR{background:#b04cff;color:#fff}
.counts{margin:6px 0;font-size:13px;color:#c8c8c8}
.links a{color:#8ab4f8;margin-right:14px;font-size:13px}
ul{margin:8px 0 0;padding-left:18px;font-size:13px}
li.MISSING{color:#ff7070}li.UNCERTAIN{color:#ffc04d}
.err{color:#d6a8ff;font-family:Consolas,monospace;font-size:13px;white-space:pre-wrap}
.hidden{display:none}
"""

_INDEX_JS = """
document.querySelectorAll('.filters button').forEach(function(b){
  b.addEventListener('click',function(){
    document.querySelectorAll('.filters button').forEach(function(x){x.classList.remove('on');});
    b.classList.add('on');
    var f=b.getAttribute('data-f');
    document.querySelectorAll('.card').forEach(function(c){
      c.classList.toggle('hidden', f!=='ALL' && c.getAttribute('data-flag')!==f);
    });
  });
});
"""


def _href(name: str) -> str:
    return html.escape(quote(name), quote=True)


def write_index(path: Path, entries: list[PhotoEntry], title: str = "cadcheck results") -> None:
    """Write one self-contained HTML page (inline CSS/JS, embedded thumbnails) listing every photo."""
    esc = html.escape
    flags = ["FAIL", "CHECK", "OK", "ERROR"]
    n = {f: sum(e.flag == f for e in entries) for f in flags}
    buttons = [f'<button class="on" data-f="ALL">All ({len(entries)})</button>']
    buttons += [f'<button data-f="{f}">{f} ({n[f]})</button>' for f in flags if n[f] or f != "ERROR"]
    cards = []
    order = {f: i for i, f in enumerate(flags)}
    for e in sorted(entries, key=lambda e: (order.get(e.flag, 9), e.case, e.photo)):
        if e.thumb_b64:
            img = f'<img alt="overlay" src="data:image/jpeg;base64,{e.thumb_b64}">'
            thumb = f'<a href="{_href(e.overlay)}">{img}</a>' if e.overlay else img
        else:
            thumb = '<div class="none">no overlay</div>'
        c = e.counts or {}
        counts = (f"missing {c.get(MISSING, 0)} &middot; uncertain {c.get(UNCERTAIN, 0)} &middot; "
                  f"present {c.get(PRESENT, 0)} &middot; not visible {c.get('NOT_VISIBLE', 0)}") if c else ""
        links = []
        for label, target in (("overlay", e.overlay), ("evidence", e.evidence), ("JSON", e.json)):
            if target:
                links.append(f'<a href="{_href(target)}">{label}</a>')
        items = "".join(
            f'<li class="{p[0]}">{p[0]} &nbsp;id {p[1]} &nbsp;{esc(p[2])} &nbsp;score {p[3]:.2f}'
            f'{" &nbsp;(peer outlier)" if p[4] else ""}'
            f'{" &nbsp;(differs from reference)" if len(p) > 5 and p[5] else ""}</li>'
            for p in e.problems
        )
        body = f"<ul>{items}</ul>" if items else ""
        if e.error:
            body += f'<div class="err">{esc(e.error)}</div>'
        cards.append(
            f'<div class="card {e.flag}" data-flag="{e.flag}"><div class="thumb">{thumb}</div><div class="info">'
            f'<div class="title"><span class="badge {e.flag}">{e.flag}</span>{esc(e.case)} | {esc(e.photo)}</div>'
            f'<div class="counts">{counts}</div><div class="links">{"".join(links)}</div>{body}</div></div>'
        )
    stamp = time.strftime("%Y-%m-%d %H:%M")
    page = (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{esc(title)}</title><style>{_INDEX_CSS}</style></head><body>"
        f"<header><h1>{esc(title)}</h1><div class=\"meta\">{len(entries)} photo(s) &middot; generated {stamp}"
        f" &middot; cadcheck {__version__}</div><div class=\"filters\">{''.join(buttons)}</div></header>"
        f"<main>{''.join(cards) or '<p>No photos.</p>'}</main><script>{_INDEX_JS}</script></body></html>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
