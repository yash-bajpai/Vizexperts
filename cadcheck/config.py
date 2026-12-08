"""Tunable settings. Every field can be overridden from a JSON config file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MOTIONS = ("translation", "euclidean", "affine")


@dataclass
class Config:
    # Which part categories get a present/missing verdict.
    check_categories: list[str] = field(default_factory=lambda: ["bolt", "nut", "washer"])
    # Extra name -> category rules, e.g. {"BRep": "nut"}  (regex -> category)
    category_overrides: dict[str, str] = field(default_factory=dict)
    # Parts whose visible area in the mask is smaller than this are skipped.
    min_area_px: int = 300

    # Global alignment of render -> photo (ECC on gradient images).
    global_align: bool = True
    global_align_max_shift_frac: float = 0.05   # reject if larger than 5% of image width
    global_align_motion: str = "translation"    # translation | euclidean | affine

    # Local per-part search for residual misalignment (fraction of part size).
    local_search_frac: float = 0.25
    local_search_min_px: int = 6

    # Edge-matching tolerance (fraction of part size, min pixels).
    edge_tol_frac: float = 0.04
    edge_tol_min_px: int = 3

    # score = w_outline*outline_match + w_recall*edge_match + w_struct*min(1, struct/struct_norm)
    #   outline_match: share of the part's expected silhouette (from the mask) that
    #                  shows up in the photo as an edge with the same direction
    #   edge_match:    same, for all edges the render shows inside the part
    #   struct:        correlation of edge-direction fields, render vs photo
    w_outline: float = 0.60
    w_recall: float = 0.25
    w_struct: float = 0.15
    struct_norm: float = 0.30

    # Real bolts / nuts are not clocked like the CAD model. For these categories the
    # silhouette is also tried rotated by up to +-outline_rotation_deg (in steps of
    # outline_rotation_step_deg) and the best match kept. Only compact (roundish)
    # silhouettes are rotated; 0 disables. 30 covers a hexagon's 60 deg symmetry.
    outline_rotation_deg: float = 0.0
    outline_rotation_step_deg: float = 5.0
    outline_rotation_categories: list[str] = field(default_factory=lambda: ["bolt", "nut"])

    # Verdict thresholds on the combined score (0..1).
    present_threshold: float = 0.50
    missing_threshold: float = 0.45

    # Peer check: parts with the same base name (e.g. "M10_nuts_1..5") should look
    # alike in the photo. A strong outlier is moved down one level
    # (PRESENT -> UNCERTAIN, UNCERTAIN -> MISSING) unless its outline match is
    # above peer_protect_outline (1.0 = never protect).
    peer_check: bool = True
    peer_min_group: int = 3
    peer_z_threshold: float = 4.0
    peer_protect_outline: float = 0.80
    # Only compare siblings that look about the same size in this view: parts whose
    # visible area is more than peer_area_ratio x off the group median (e.g. a bolt
    # seen edge-on next to bolts seen head-on) are left out of the peer check.
    peer_area_ratio: float = 3.0

    # Reference-photo mode (fixed camera only): compare every part with the same
    # part in a known-good photo taken from the same position. `batch` looks for
    # reference_photo (a file name such as "BG_00.png") in each case folder;
    # `check --reference` overrides it. "" = off. The test photo is aligned to the
    # reference (ECC), then per part:
    #   ref_similarity = (grey-value NCC + edge-direction agreement) / 2, inside the mask,
    # at the best pose within +-ref_search_frac (of the part size) shift and, for
    # roundish parts, +-ref_rotation_deg rotation (a refitted bolt is rarely clocked
    # the same way; 0 = no rotation). Below ref_threshold the part moves down one
    # level (PRESENT -> UNCERTAIN -> MISSING).
    reference_photo: str = ""
    ref_threshold: float = 0.70
    ref_search_frac: float = 0.15
    ref_rotation_deg: float = 180.0

    # Output
    overlay_max_width: int = 2400
    jpeg_quality: int = 90

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        cfg = cls()
        if path:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError(f"Config {path} must be a JSON object")
            valid = {f.name for f in fields(cls)}
            unknown = set(data) - valid
            if unknown:
                raise ValueError(f"Unknown config keys: {sorted(unknown)}")
            for k, v in data.items():
                setattr(cfg, k, v)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ValueError listing every setting that is out of range."""
        errs = []
        try:
            lo, hi = float(self.missing_threshold), float(self.present_threshold)
            if not 0.0 <= lo <= hi <= 1.0:
                errs.append(f"need 0 <= missing_threshold ({lo}) <= present_threshold ({hi}) <= 1")
        except (TypeError, ValueError):
            errs.append("missing_threshold and present_threshold must be numbers")
        if self.global_align_motion not in MOTIONS:
            errs.append(f"global_align_motion must be one of {list(MOTIONS)}, got {self.global_align_motion!r}")
        for k in ("w_outline", "w_recall", "w_struct"):
            v = getattr(self, k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                errs.append(f"{k} must be a non-negative number, got {v!r}")
        if not isinstance(self.struct_norm, (int, float)) or self.struct_norm <= 0:
            errs.append(f"struct_norm must be > 0, got {self.struct_norm!r}")
        if not isinstance(self.outline_rotation_deg, (int, float)) or not 0 <= self.outline_rotation_deg <= 180:
            errs.append(f"outline_rotation_deg must be in 0..180, got {self.outline_rotation_deg!r}")
        if not isinstance(self.outline_rotation_step_deg, (int, float)) or self.outline_rotation_step_deg < 1:
            errs.append(f"outline_rotation_step_deg must be >= 1, got {self.outline_rotation_step_deg!r}")
        if not isinstance(self.peer_area_ratio, (int, float)) or self.peer_area_ratio < 1:
            errs.append(f"peer_area_ratio must be >= 1, got {self.peer_area_ratio!r}")
        if not isinstance(self.reference_photo, str):
            errs.append(f"reference_photo must be a file name (string), got {self.reference_photo!r}")
        if not isinstance(self.ref_threshold, (int, float)) or isinstance(self.ref_threshold, bool) \
                or not 0 <= self.ref_threshold <= 1:
            errs.append(f"ref_threshold must be in 0..1, got {self.ref_threshold!r}")
        if not isinstance(self.ref_search_frac, (int, float)) or not 0 <= self.ref_search_frac <= 1:
            errs.append(f"ref_search_frac must be in 0..1, got {self.ref_search_frac!r}")
        if not isinstance(self.ref_rotation_deg, (int, float)) or not 0 <= self.ref_rotation_deg <= 180:
            errs.append(f"ref_rotation_deg must be in 0..180, got {self.ref_rotation_deg!r}")
        if errs:
            raise ValueError("Invalid config: " + "; ".join(errs))

    def to_dict(self) -> dict:
        return asdict(self)
