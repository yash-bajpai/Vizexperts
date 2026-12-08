"""Suggest score thresholds from labelled results.

Truth CSV columns:  [case,]photo,stencil,expected
  - case:     optional; the case name as in summary.csv (e.g. TestCase2/FG_00).
              Needed when two cases have photos with the same file name.
  - photo:    file name of the photo (as in summary.csv), e.g. BG_00_TestImage.png
  - stencil:  stencil value of the part
  - expected: PRESENT or MISSING
Parts that are not listed are assumed PRESENT (unless --unlisted skip).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _load_summary(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["status"] in ("PRESENT", "MISSING", "UNCERTAIN")]


def _load_truth(path: Path) -> tuple[dict[tuple[str, str, int], str], bool]:
    truth = {}
    with path.open(encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        has_case = "case" in (reader.fieldnames or [])
        for r in reader:
            case = r["case"].strip() if has_case else ""
            truth[(case, Path(r["photo"].strip()).name, int(r["stencil"]))] = r["expected"].strip().upper()
    return truth, has_case


def tune(summary_csv: str | Path, truth_csv: str | Path, unlisted: str = "present") -> str:
    rows = _load_summary(Path(summary_csv))
    truth, has_case = _load_truth(Path(truth_csv))
    lines: list[str] = []
    if not has_case:
        seen: dict[str, set] = {}
        for r in rows:
            seen.setdefault(Path(r["photo"]).name, set()).add(r["case"])
        dup = sorted(p for p, cs in seen.items() if len(cs) > 1)
        if dup:
            lines.append(f"warning: photo name(s) {dup} occur in several cases; add a 'case' column "
                         "to the truth CSV, otherwise labels apply to all of them.")
    scores, labels, statuses, peer_caught = [], [], [], []
    for r in rows:
        key = (r["case"] if has_case else "", Path(r["photo"]).name, int(r["stencil"]))
        exp = truth.get(key)
        if exp is None:
            if unlisted == "skip":
                continue
            exp = "PRESENT"
        scores.append(float(r["score"]))
        labels.append(1 if exp == "PRESENT" else 0)
        statuses.append(r["status"])
        peer_caught.append(exp != "PRESENT" and r.get("peer_outlier") == "True")
    if not scores:
        return "No labelled parts found - check case / photo names / stencil values in the truth CSV."
    s, y = np.array(scores), np.array(labels)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    lines.append(f"Labelled parts: {len(y)}  (present {n_pos}, missing {n_neg})")
    st = np.array(statuses)
    lines.append("Current verdicts (incl. peer check):")
    for name, mask in (("  truly PRESENT", y == 1), ("  truly MISSING", y == 0)):
        lines.append(f"{name}: " + ", ".join(f"{k}={int(((st == k) & mask).sum())}" for k in ("PRESENT", "UNCERTAIN", "MISSING")))
    pc = np.array(peer_caught)
    if pc.any():
        lines.append(f"{int(pc.sum())} missing part(s) already flagged by the peer check are left out of the threshold search.")
        s, y = s[~pc], y[~pc]
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    lines.append("Threshold search on the score alone (the peer check is applied on top):")
    if n_neg == 0 or n_pos == 0:
        lines.append("Need both PRESENT and MISSING examples to tune thresholds.")
        return "\n".join(lines)

    cands = np.unique(np.round(s, 3))
    best = None
    for t in cands:
        pred = (s >= t).astype(int)
        tpr = ((pred == 1) & (y == 1)).sum() / n_pos
        tnr = ((pred == 0) & (y == 0)).sum() / n_neg
        bal = 0.5 * (tpr + tnr)
        if best is None or bal > best[0] + 1e-9:
            best = (bal, t, tpr, tnr)
    bal, t, tpr, tnr = best
    pos_min = s[y == 1].min()
    neg_max = s[y == 0].max()
    lines += [
        f"Lowest PRESENT score : {pos_min:.3f}",
        f"Highest MISSING score: {neg_max:.3f}",
        f"Best single cut      : {t:.3f}  (balanced accuracy {bal:.1%}; present kept {tpr:.1%}, missing caught {tnr:.1%})",
    ]
    if neg_max < pos_min:
        lo, hi = neg_max, pos_min
        gap = hi - lo
        lines.append(f"Classes separate cleanly. Suggested: missing_threshold={lo + 0.25 * gap:.3f}, "
                     f"present_threshold={lo + 0.75 * gap:.3f}")
    else:
        lines.append(f"Classes overlap. Suggested: missing_threshold={t - 0.02:.3f}, present_threshold={t + 0.02:.3f} "
                     "(parts in between become UNCERTAIN)")
    lines.append("Put these in a config JSON and pass it with --config.")
    return "\n".join(lines)
