"""Core inspection: align render to photo, then score every part."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .io import Part, resize_nearest

PRESENT, MISSING, UNCERTAIN = "PRESENT", "MISSING", "UNCERTAIN"


@dataclass
class PartResult:
    stencil: int
    name: str
    category: str
    status: str
    score: float
    area_px: int
    bbox: list[int]                 # x, y, w, h in photo pixels (after shift)
    shift: list[int]                # local dx, dy applied
    features: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return img


def _grad(gray: np.ndarray, sigma: float) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _orient_field(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Polarity-invariant gradient field: (m*cos2t, m*sin2t). Edges with the same
    direction agree whether the part is lighter or darker than its surroundings."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m2 = gx * gx + gy * gy + 1e-6
    m = np.sqrt(m2)
    c2 = (gx * gx - gy * gy) / m2
    s2 = (2 * gx * gy) / m2
    return np.dstack([m * c2, m * s2]).astype(np.float32)


def _edge_orient_bins(gray: np.ndarray, sigma: float, nbins: int) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ang = (np.arctan2(gy, gx) % np.pi)  # 0..pi
    return np.minimum((ang / np.pi * nbins).astype(np.int8), nbins - 1)


def _canny(gray: np.ndarray, sigma: float, lo: float, hi: float) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.Canny(g, lo, hi, L2gradient=True) > 0


def _auto_canny_thresholds(gray: np.ndarray, region: np.ndarray, sigma: float) -> tuple[float, float]:
    g = _grad(gray, sigma)
    vals = g[region] if region.any() else g.ravel()
    hi = float(np.percentile(vals, 90))
    hi = max(hi, 20.0)
    return 0.5 * hi, hi


# --------------------------------------------------------------------------- #
# Global alignment
# --------------------------------------------------------------------------- #
def global_align(render: np.ndarray, photo: np.ndarray, fg_region: np.ndarray, cfg: Config):
    """Estimate a small warp that maps render pixels onto the photo.

    Returns (warp 2x3 float32 or None, info dict). None means "keep as is".
    """
    h, w = photo.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = (int(w * scale), int(h * scale))
    r = cv2.resize(_gray(render), small, interpolation=cv2.INTER_AREA)
    p = cv2.resize(_gray(photo), small, interpolation=cv2.INTER_AREA)
    m = cv2.resize(fg_region.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    rg, pg = _grad(r, 1.5), _grad(p, 1.5)
    rg /= rg.max() + 1e-6
    pg /= pg.max() + 1e-6

    motion = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }[cfg.global_align_motion]
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(pg, rg, warp, motion, crit, m, 5)
    except cv2.error as e:  # did not converge
        return None, {"applied": False, "reason": f"ECC failed: {str(e).splitlines()[-1][:80]}"}

    warp_full = warp.copy()
    warp_full[:, 2] /= scale
    shift = float(np.hypot(*warp_full[:, 2]))
    if shift > cfg.global_align_max_shift_frac * w:
        return None, {"applied": False, "reason": f"shift {shift:.0f}px too large", "ecc": float(cc)}
    return warp_full, {"applied": True, "dx": float(warp_full[0, 2]), "dy": float(warp_full[1, 2]), "ecc": float(cc)}


def apply_warp(render: np.ndarray, stencil: np.ndarray, warp: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape[:2]
    # ECC warp maps photo coords -> render coords, so use WARP_INVERSE_MAP.
    flags = cv2.WARP_INVERSE_MAP
    r = cv2.warpAffine(render, warp, (w, h), flags=cv2.INTER_LINEAR | flags, borderValue=0)
    if stencil.dtype in (np.uint8, np.uint16):
        s = cv2.warpAffine(stencil, warp, (w, h), flags=cv2.INTER_NEAREST | flags, borderValue=0)
    else:  # int32 ids (> 65535): float32 holds them exactly up to 2**24
        s = cv2.warpAffine(stencil.astype(np.float32), warp, (w, h), flags=cv2.INTER_NEAREST | flags,
                           borderValue=0).astype(stencil.dtype)
    return r, s


# --------------------------------------------------------------------------- #
# Per-part geometry in one pass
# --------------------------------------------------------------------------- #
@dataclass
class PartGeom:
    area: int
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive


def part_stats(stencil: np.ndarray) -> dict[int, PartGeom]:
    """Area and bounding box of every non-zero id, in one pass over the image.

    Replaces a full-image ``stencil == id`` scan per part.
    """
    flat = stencil.ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return {}
    vals = flat[idx]
    order = np.argsort(vals, kind="stable")  # stable: pixel order (row-major) kept within each id
    vals, idx = vals[order], idx[order]
    W = stencil.shape[1]
    ys, xs = np.divmod(idx, W)
    starts = np.flatnonzero(np.r_[True, vals[1:] != vals[:-1]])
    ends = np.r_[starts[1:], vals.size]
    x0 = np.minimum.reduceat(xs, starts)
    x1 = np.maximum.reduceat(xs, starts) + 1
    y0 = ys[starts]          # row-major order -> first pixel has the smallest y
    y1 = ys[ends - 1] + 1
    return {
        int(v): PartGeom(int(e - s), int(a), int(b), int(c), int(d))
        for v, s, e, a, b, c, d in zip(vals[starts], starts, ends, x0, y0, x1, y1)
    }


# --------------------------------------------------------------------------- #
# Per-part scoring
# --------------------------------------------------------------------------- #
NBINS = 8  # edge-direction bins over 0..180 deg


def _oriented_dt(edges: np.ndarray, bins: np.ndarray) -> list[np.ndarray]:
    """For each direction bin b: distance to the nearest edge pixel whose direction
    is in b-1, b or b+1 (so +-1.5 bins = +-34 deg tolerance)."""
    out = []
    for b in range(NBINS):
        near = (bins == b) | (bins == (b - 1) % NBINS) | (bins == (b + 1) % NBINS)
        e = edges & near
        out.append(cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3))
    return out


def _oriented_match(src_edges, src_bins, dts, tol) -> tuple[float, int]:
    n = int(src_edges.sum())
    if n == 0:
        return 0.0, 0
    hit = np.zeros(src_edges.shape, bool)
    for b in range(NBINS):
        sel = src_edges & (src_bins == b)
        if sel.any():
            hit[sel] = dts[b][sel] <= tol
    return float(hit[src_edges].mean()), n


def _outline_recall(mask_u8: np.ndarray, dt_p, tol: float, size: int) -> float:
    outline = (mask_u8 - cv2.erode(mask_u8, np.ones((3, 3), np.uint8))) > 0
    # ignore outline pixels that touch the image border or the crop border
    outline[[0, -1], :] = False
    outline[:, [0, -1]] = False
    mb = _edge_orient_bins((mask_u8 * 255).astype(np.uint8), max(1.0, size / 80.0), NBINS)
    return _oriented_match(outline, mb, dt_p, tol)[0]


def _is_compact(mask_u8: np.ndarray, min_fill: float = 0.6) -> bool:
    """True for roundish shapes (hex head, nut seen from the front): area at least
    min_fill of the enclosing circle. Slivers and partly hidden parts are not
    rotated: their visible edge is set by what hides them, not by the part."""
    pts = cv2.findNonZero(mask_u8)
    if pts is None:
        return False
    (_, _), r = cv2.minEnclosingCircle(pts)
    return float(mask_u8.sum()) >= min_fill * np.pi * max(r, 1.0) ** 2


def _rotate_mask(mask_u8: np.ndarray, angle: float) -> np.ndarray:
    m = cv2.moments(mask_u8, binaryImage=True)
    c = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (mask_u8.shape[1] / 2, mask_u8.shape[0] / 2)
    rot = cv2.getRotationMatrix2D(c, angle, 1.0)
    return cv2.warpAffine(mask_u8, rot, (mask_u8.shape[1], mask_u8.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def _score_part(sv, geom: PartGeom, stencil, ctx, cfg: Config, rotate: bool = False):
    H, W = stencil.shape
    area = geom.area
    x0, x1, y0, y1 = geom.x0, geom.x1, geom.y0, geom.y1
    size = max(x1 - x0, y1 - y0)

    search = int(max(cfg.local_search_min_px, cfg.local_search_frac * size))
    margin = int(np.ceil(0.15 * size)) + 2
    tol = max(cfg.edge_tol_min_px, cfg.edge_tol_frac * size)

    tx0, ty0 = max(0, x0 - margin), max(0, y0 - margin)
    tx1, ty1 = min(W, x1 + margin), min(H, y1 + margin)
    sx0, sy0 = max(0, tx0 - search), max(0, ty0 - search)
    sx1, sy1 = min(W, tx1 + search), min(H, ty1 + search)

    st_crop = stencil[ty0:ty1, tx0:tx1]
    Mi = st_crop == sv
    k = np.ones((margin * 2 + 1,) * 2, np.uint8)
    Md = cv2.dilate(Mi.astype(np.uint8), k) > 0
    weight = Md.astype(np.float32)

    # ---- 1. structural match of edge directions (polarity invariant) ----
    tmpl = ctx["r_or"][ty0:ty1, tx0:tx1] * weight[:, :, None]
    win = ctx["p_or"][sy0:sy1, sx0:sx1]
    feats: dict = {}
    oy, ox = ty0 - sy0, tx0 - sx0
    if tmpl.std() < 1e-3 or win.shape[0] < tmpl.shape[0] or win.shape[1] < tmpl.shape[1]:
        dx = dy = 0
        struct = 0.0
    else:
        w2 = np.dstack([weight, weight])
        res = cv2.matchTemplate(win, tmpl, cv2.TM_CCORR_NORMED, mask=w2)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
        dist = np.hypot(yy - oy, xx - ox) / max(search, 1)
        iy, ix = np.unravel_index(int(np.argmax(res - 0.05 * dist)), res.shape)
        struct = float(res[iy, ix])
        dx, dy = int(ix - ox), int(iy - oy)

    px0, py0 = tx0 + dx, ty0 + dy
    px1, py1 = px0 + (tx1 - tx0), py0 + (ty1 - ty0)
    if px0 < 0 or py0 < 0 or px1 > W or py1 > H:
        dx = dy = 0
        px0, py0, px1, py1 = tx0, ty0, tx1, ty1

    # ---- 2. oriented chamfer: do the expected edges appear, with the right direction? ----
    Mreg = cv2.dilate(Mi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    re_all = ctx["r_edges"][ty0:ty1, tx0:tx1]
    pe_all = ctx["p_edges"][py0:py1, px0:px1]
    rb = ctx["r_bins"][ty0:ty1, tx0:tx1]
    pb = ctx["p_bins"][py0:py1, px0:px1]
    dt_p = _oriented_dt(pe_all, pb)
    dt_r = _oriented_dt(re_all, rb)
    recall, n_re = _oriented_match(re_all & Mreg, rb, dt_p, tol)
    precision, n_pe = _oriented_match(pe_all & Mi, pb, dt_r, tol)

    # ---- 2b. silhouette: does the photo show the part's expected outline? ----
    # Outline pixels of the mask, with their direction, compared to photo edges.
    Mi_u8 = Mi.astype(np.uint8)
    outline_recall = _outline_recall(Mi_u8, dt_p, tol, size)
    feats["outline_rotation"] = 0
    if rotate and cfg.outline_rotation_deg > 0 and _is_compact(Mi_u8):
        # Real bolt heads / nuts are not clocked like the CAD model: also try the
        # silhouette rotated about its centre and keep the best match.
        step = max(1, int(cfg.outline_rotation_step_deg))
        for ang in range(step, int(cfg.outline_rotation_deg) + 1, step):
            for a in (ang, -ang):
                rr = _outline_recall(_rotate_mask(Mi_u8, a), dt_p, tol, size)
                if rr > outline_recall:
                    outline_recall, feats["outline_rotation"] = rr, a

    # ---- 3. appearance inside the part vs a ring around it (photo) - for the peer check ----
    ring = Md & ~Mi
    inner = cv2.erode(Mi_u8, np.ones((3, 3), np.uint8)) > 0
    if not inner.any():
        inner = Mi
    pg = ctx["p_grad"][py0:py1, px0:px1]
    pgray = ctx["p_gray"][py0:py1, px0:px1].astype(np.float32)
    inside_e = float(pg[inner].mean()) if inner.any() else 0.0
    ring_e = float(pg[ring].mean()) if ring.any() else 0.0
    peer_vec = [
        float(pgray[inner].mean() - (pgray[ring].mean() if ring.any() else pgray[inner].mean())),
        float(np.log((inside_e + 1.0) / (ring_e + 1.0))),
        float(pgray[inner].std()),
    ]

    score = (cfg.w_outline * outline_recall
             + cfg.w_recall * recall
             + cfg.w_struct * float(np.clip(struct / cfg.struct_norm, 0.0, 1.0)))
    feats.update(
        peer_vec=[round(v, 3) for v in peer_vec],
        outline_recall=round(outline_recall, 4),
        struct=round(struct, 4),
        edge_recall=round(recall, 4),
        edge_precision=round(precision, 4),
        render_edge_px=n_re,
        photo_edge_px=n_pe,
        edge_density_ratio=round(n_pe / max(int((re_all & Mi).sum()), 1), 3),
        texture_inside=round(inside_e, 2),
        texture_ring=round(ring_e, 2),
        tol_px=round(float(tol), 1),
        search_px=search,
    )
    bbox = [int(x0 + dx), int(y0 + dy), int(x1 - x0), int(y1 - y0)]
    return score, bbox, [dx, dy], area, feats


# --------------------------------------------------------------------------- #
# Reference-photo comparison (fixed camera)
# --------------------------------------------------------------------------- #
def align_reference(reference: np.ndarray, photo: np.ndarray, fg_region: np.ndarray, cfg: Config):
    """Bring a known-good photo into the test photo's pixel frame (ECC, as global_align).

    Returns (reference_aligned or None, valid-pixel mask, info).
    """
    if reference.shape[:2] != photo.shape[:2]:
        reference = cv2.resize(reference, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_AREA)
    warp, info = global_align(reference, photo, fg_region, cfg)
    if warp is None:
        return None, None, info
    h, w = photo.shape[:2]
    flags = cv2.WARP_INVERSE_MAP
    ref = cv2.warpAffine(reference, warp, (w, h), flags=cv2.INTER_LINEAR | flags, borderValue=0)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), warp, (w, h), flags=cv2.INTER_NEAREST | flags, borderValue=0) > 0
    return ref, valid, info


REF_SIZE = 80        # parts are compared at about this many pixels across
REF_ROT_STEP = 6     # degrees between tried rotations


def _masked_std(a: np.ndarray, m: np.ndarray) -> float:
    v = a[m > 0]
    return float(v.std()) if v.size else 0.0


def _ref_similarity(sv, geom: PartGeom, stencil, shift, p_gray, ref_gray, ref_valid, cfg: Config) -> dict | None:
    """How much the part looks like the same part in the aligned reference photo.

    The reference part (its mask pixels) is searched for in the test photo over
    small shifts (+-ref_search_frac of its size) and, for roundish parts (bolt
    heads, nuts, washers), over rotations up to +-ref_rotation_deg: a part that
    was taken off and refitted rarely sits at the same angle. At the best pose:
      grey NCC inside the mask, and edge-direction agreement inside the slightly
      grown mask (its outline included); ref_similarity is their mean, clipped to 0..1.
    Returns None if the part is not fully inside the reference.
    """
    H, W = stencil.shape
    dx, dy = shift
    size = max(geom.x1 - geom.x0, geom.y1 - geom.y0)
    pad = int(np.ceil(cfg.ref_search_frac * size)) + 4
    # crop box in stencil coords, kept so that box + (dx, dy) stays inside the image
    sx0, sy0 = max(geom.x0 - pad, 0, -dx), max(geom.y0 - pad, 0, -dy)
    sx1, sy1 = min(geom.x1 + pad, W, W - dx), min(geom.y1 + pad, H, H - dy)
    if sx1 - sx0 < 8 or sy1 - sy0 < 8:
        return None
    px0, py0, px1, py1 = sx0 + dx, sy0 + dy, sx1 + dx, sy1 + dy   # same box in photo coords
    M = (stencil[sy0:sy1, sx0:sx1] == sv).astype(np.uint8)
    if ref_valid[py0:py1, px0:px1][M > 0].mean() < 0.95:
        return None

    # work at ~REF_SIZE px across the part: fast, and sensor noise / JPEG blocks average out
    f = min(1.0, REF_SIZE / size)
    dsize = (max(8, int(round((sx1 - sx0) * f))), max(8, int(round((sy1 - sy0) * f))))
    R = cv2.resize(ref_gray[py0:py1, px0:px1], dsize, interpolation=cv2.INTER_AREA).astype(np.float32)
    T = cv2.resize(p_gray[py0:py1, px0:px1], dsize, interpolation=cv2.INTER_AREA).astype(np.float32)
    Ms = cv2.resize(M, dsize, interpolation=cv2.INTER_NEAREST)
    if Ms.sum() < 16:
        return None
    s = max(2, int(round(cfg.ref_search_frac * size * f)))
    oT = _orient_field(T, 1.0)

    angles = [0]
    if cfg.ref_rotation_deg > 0 and _is_compact(Ms):
        lim = min(180, int(cfg.ref_rotation_deg))
        angles += [a for k in range(REF_ROT_STEP, lim + 1, REF_ROT_STEP) for a in (k, -k) if a != -180]
    mo = cv2.moments(Ms, binaryImage=True)
    centre = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"])
    grow = np.ones((3, 3), np.uint8)

    best = None   # (gray_ncc, angle, (ox, oy), Rr, Mr, box)
    for a in angles:
        if a:
            rot = cv2.getRotationMatrix2D(centre, a, 1.0)
            Rr = cv2.warpAffine(R, rot, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Mr = cv2.warpAffine(Ms, rot, dsize, flags=cv2.INTER_NEAREST)
        else:
            Rr, Mr = R, Ms
        ys, xs = np.nonzero(cv2.dilate(Mr, grow))
        if ys.size < 16:
            continue
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        tm = Mr[by0:by1, bx0:bx1]
        if _masked_std(Rr[by0:by1, bx0:bx1], tm) < 2.0:
            # featureless reference part: only "still featureless" counts as the same
            same = _masked_std(T[by0:by1, bx0:bx1], tm) < 2.0
            best = (1.0 if same else 0.0, 0, (0, 0), Rr, Mr, (bx0, by0, bx1, by1))
            break
        wx0, wy0 = max(0, bx0 - s), max(0, by0 - s)
        win = T[wy0:min(dsize[1], by1 + s), wx0:min(dsize[0], bx1 + s)]
        res = cv2.matchTemplate(win, Rr[by0:by1, bx0:bx1], cv2.TM_CCOEFF_NORMED, mask=tm.astype(np.float32))
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
        v = float(res[iy, ix])
        if best is None or v > best[0] + 1e-6:   # ties keep the unrotated, earlier pose
            best = (v, a, (wx0 + int(ix) - bx0, wy0 + int(iy) - by0), Rr, Mr, (bx0, by0, bx1, by1))
    if best is None:
        return None
    gray_ncc, angle, (ox, oy), Rr, Mr, (bx0, by0, bx1, by1) = best

    # edge directions at the best pose, inside the grown mask (outline included)
    me = cv2.dilate(Mr, grow)[by0:by1, bx0:bx1] > 0
    oR = _orient_field(Rr, 1.0)[by0:by1, bx0:bx1][me]
    oTc = oT[by0 + oy:by1 + oy, bx0 + ox:bx1 + ox][me]
    den = float(np.sqrt((oR * oR).sum() * (oTc * oTc).sum()))
    edge = float((oR * oTc).sum()) / den if den > 1e-3 else (1.0 if gray_ncc >= 1.0 else 0.0)

    sim = 0.5 * float(np.clip(gray_ncc, 0, 1)) + 0.5 * float(np.clip(edge, 0, 1))
    return {
        "ref_similarity": round(sim, 4),
        "ref_gray_ncc": round(gray_ncc, 4),
        "ref_edge": round(edge, 4),
        "ref_rotation": angle,
        "ref_shift": [int(round(ox / f)), int(round(oy / f))],
    }


def _reference_check(results: list[PartResult], geoms: dict[int, PartGeom], stencil, photo, reference,
                     cfg: Config, fg_region: np.ndarray) -> dict:
    """Move parts that differ from the known-good reference photo down one level."""
    ref, valid, ainfo = align_reference(reference, photo, fg_region, cfg)
    info: dict = {"align": ainfo}
    if ref is None:
        info.update(applied=False, reason=f"could not align the reference: {ainfo.get('reason', '?')}")
        return info
    p_gray, r_gray = _gray(photo), _gray(ref)
    checked = []
    for r in results:
        if r.status not in (PRESENT, UNCERTAIN, MISSING):
            continue
        f = _ref_similarity(r.stencil, geoms[r.stencil], stencil, r.shift, p_gray, r_gray, valid, cfg)
        if f is None:
            r.features["ref_skipped"] = "part not fully inside the aligned reference"
            continue
        r.features.update(f)
        checked.append(r)
    below = [r for r in checked if r.features["ref_similarity"] < cfg.ref_threshold]
    present = [r for r in checked if r.status == PRESENT]
    info["parts_compared"] = len(checked)
    info["parts_below_threshold"] = len(below)
    # Guard against a moved camera / wrong reference: if most parts that look fine on
    # their own differ from the reference, the reference does not fit this photo.
    if present and sum(r in below for r in present) > len(present) / 2:
        info.update(applied=False, reason=f"{sum(r in below for r in present)} of {len(present)} present parts "
                                          "differ from the reference - camera moved or wrong reference photo?")
        return info
    order = [PRESENT, UNCERTAIN, MISSING]
    for r in below:
        if r.status != MISSING:
            r.features["ref_flag"] = True
            r.status = order[order.index(r.status) + 1]
    info["applied"] = True
    return info


def inspect_photo(
    render: np.ndarray,
    photo: np.ndarray,
    stencil: np.ndarray,
    parts: dict[int, Part],
    cfg: Config,
    reference: np.ndarray | None = None,
) -> tuple[list[PartResult], dict, np.ndarray, np.ndarray]:
    """Score every checkable part.

    `reference`: optional known-good photo from the same fixed camera; parts that
    look different from it are moved down one level (see Config.ref_threshold).

    Returns (results, run_info, render_aligned, stencil_aligned); the aligned
    arrays are in photo pixel coordinates and are used for drawing reports.
    """
    info: dict = {}
    if render.shape[:2] != photo.shape[:2]:
        render = cv2.resize(render, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_LINEAR)
    stencil = resize_nearest(stencil, photo.shape[:2])
    fg_render = stencil > 0   # in render (= reference camera) coordinates

    if cfg.global_align:
        warp, ginfo = global_align(render, photo, stencil > 0, cfg)
        info["global_align"] = ginfo
        if warp is not None:
            render, stencil = apply_warp(render, stencil, warp, photo.shape)
    else:
        info["global_align"] = {"applied": False, "reason": "disabled"}

    rgray, pgray = _gray(render), _gray(photo)
    # smoothing scale follows image size (photos here are 3-12 MP)
    sigma = max(1.0, min(photo.shape[:2]) / 1500.0)
    fg = stencil > 0
    r_lo, r_hi = _auto_canny_thresholds(rgray, fg, sigma)
    p_lo, p_hi = _auto_canny_thresholds(pgray, fg, sigma)
    ctx = {
        "r_or": _orient_field(rgray, sigma),
        "p_or": _orient_field(pgray, sigma),
        "p_grad": _grad(pgray, sigma),
        "p_gray": pgray,
        "r_edges": _canny(rgray, sigma, r_lo, r_hi),
        "p_edges": _canny(pgray, sigma, p_lo, p_hi),
        "r_bins": _edge_orient_bins(rgray, sigma, NBINS),
        "p_bins": _edge_orient_bins(pgray, sigma, NBINS),
    }
    info["canny"] = {"render": [round(r_lo, 1), round(r_hi, 1)], "photo": [round(p_lo, 1), round(p_hi, 1)], "sigma": sigma}

    geoms = part_stats(stencil)
    unknown = sorted(set(geoms) - set(parts))
    if unknown:
        warnings.warn(f"Mask has stencil values not in the JSON: {unknown}", stacklevel=2)

    results: list[PartResult] = []
    for sv, part in sorted(parts.items()):
        if part.category not in cfg.check_categories:
            continue
        geom = geoms.get(sv)
        if geom is None:
            results.append(PartResult(sv, part.name, part.category, "NOT_VISIBLE", 0.0, 0, [0, 0, 0, 0], [0, 0],
                                      {"reason": "not in mask (hidden in this view)"}))
            continue
        if geom.area < cfg.min_area_px:
            results.append(PartResult(sv, part.name, part.category, "NOT_VISIBLE", 0.0, geom.area, [0, 0, 0, 0], [0, 0],
                                      {"reason": f"visible area {geom.area}px < min_area_px"}))
            continue
        rotate = part.category in cfg.outline_rotation_categories
        score, bbox, shift, area, feats = _score_part(sv, geom, stencil, ctx, cfg, rotate=rotate)
        if score >= cfg.present_threshold:
            status = PRESENT
        elif score < cfg.missing_threshold:
            status = MISSING
        else:
            status = UNCERTAIN
        results.append(PartResult(sv, part.name, part.category, status, round(score, 4), area, bbox, shift, feats))

    if reference is not None:
        info["reference"] = _reference_check(results, geoms, stencil, photo, reference, cfg, fg_render)
    if cfg.peer_check:
        _peer_check(results, cfg)
    return results, info, render, stencil


_PEER_FLOORS = np.array([8.0, 0.15, 5.0])  # minimum spread per peer feature


def peer_group(name: str) -> str:
    """'M10_nuts_5' -> 'm10_nuts', 'Large_washer-2' -> 'large_washer'."""
    return re.sub(r"[\s._\-]*\d+(\.\d+)?$", "", name.strip()).lower() or name.lower()


def _peer_check(results: list[PartResult], cfg: Config) -> None:
    groups: dict[str, list[PartResult]] = {}
    for r in results:
        if "peer_vec" in r.features:
            groups.setdefault(peer_group(r.name), []).append(r)
    order = [PRESENT, UNCERTAIN, MISSING]
    for key, all_members in groups.items():
        # siblings must look comparable in this view: drop parts far off the median visible area
        med_area = float(np.median([m.area_px for m in all_members]))
        members = []
        for m in all_members:
            if med_area / cfg.peer_area_ratio <= m.area_px <= med_area * cfg.peer_area_ratio:
                members.append(m)
            else:
                m.features["peer_group"] = key
                m.features["peer_skipped"] = f"visible area {m.area_px}px vs group median {med_area:.0f}px"
        if len(members) < cfg.peer_min_group:
            continue
        V = np.array([m.features["peer_vec"] for m in members], dtype=float)
        med = np.median(V, axis=0)
        mad = np.maximum(1.4826 * np.median(np.abs(V - med), axis=0), _PEER_FLOORS)
        Z = np.abs(V - med) / mad
        for m, z in zip(members, Z):
            zmax = float(np.sqrt((z ** 2).sum()))  # combined deviation over all peer features
            m.features["peer_group"] = key
            m.features["peer_z"] = round(zmax, 2)
            if zmax > cfg.peer_z_threshold and m.status != MISSING \
                    and m.features.get("outline_recall", 0) <= cfg.peer_protect_outline:
                m.features["peer_outlier"] = True
                m.status = order[order.index(m.status) + 1]
