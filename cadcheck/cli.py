"""Command line interface:  cadcheck check | batch | tune | mask-info | init-config"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from . import __version__
from .config import Config
from .inspect import MISSING, UNCERTAIN, inspect_photo
from .io import Case, decode_stencil, discover_cases, load_labels, load_stencil, read_image, write_image
from .report import (
    PhotoEntry,
    draw_evidence,
    draw_overlay,
    make_entry,
    result_rows,
    summarise,
    write_csv,
    write_index,
    write_json,
)

# Errors that mean "this input is bad", as opposed to a bug in cadcheck.
INPUT_ERRORS = (OSError, ValueError, cv2.error)


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def _err_text(e: BaseException) -> str:
    msg = str(e).strip().splitlines()
    return f"{type(e).__name__}: {msg[-1] if msg else ''}"


@dataclass
class CaseRun:
    rows: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    n_missing: int = 0
    n_ok: int = 0       # photos that were checked
    n_failed: int = 0   # photos that could not be checked


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return a.resolve() == b.resolve()


def reference_for(case: Case, cfg: Config, explicit: str | None = None) -> Path | None:
    """The known-good photo for a case: `explicit` (check --reference) or
    cfg.reference_photo looked up in the case folder. A configured name that is
    not in the folder is reported and the case runs without a reference."""
    if explicit:
        return Path(explicit)
    if not cfg.reference_photo:
        return None
    ref = case.render.parent / cfg.reference_photo
    if not ref.is_file():
        warnings.warn(f"{case.name}: reference photo {cfg.reference_photo!r} not found in {case.render.parent}; "
                      "checking without a reference", stacklevel=2)
        return None
    return ref


def run_case(case: Case, out_dir: Path, cfg: Config, quiet: bool = False, reference: Path | None = None) -> CaseRun:
    """Check every photo of a case. A photo that fails is reported and skipped;
    an error in the shared inputs (labels, render, mask, reference) fails every photo."""
    run = CaseRun()
    try:
        parts = load_labels(case.labels, cfg.category_overrides)
        render = read_image(case.render)
        stencil = load_stencil(case.mask, set(parts))   # read once per case, resized per photo if needed
        ref_img = read_image(reference) if reference is not None else None
    except Exception as e:  # report and let the caller continue with other cases
        msg = f"case inputs: {_err_text(e)}"
        print(f"\n[ERROR] {case.name}: {msg}")
        for photo_path in case.photos:
            run.entries.append(PhotoEntry(case.name, photo_path.name, "ERROR", error=msg))
        run.n_failed += len(case.photos)
        return run

    for photo_path in case.photos:
        t0 = time.time()
        try:
            photo = read_image(photo_path)
            is_ref = reference is not None and _same_file(photo_path, reference)
            results, info, render_al, stencil_al = inspect_photo(render, photo, stencil, parts, cfg,
                                                                 None if is_ref else ref_img)
            if reference is not None:
                info.setdefault("reference", {"applied": False, "reason": "this is the reference photo"})
                info["reference"]["photo"] = reference.name
            info["seconds"] = round(time.time() - t0, 2)

            stem = _safe(f"{case.name}__{photo_path.stem}".replace("/", "__"))
            overlay = draw_overlay(photo, stencil_al, results, f"{case.name} | {photo_path.name}", cfg.overlay_max_width)
            ov_name, ev_name, js_name = f"{stem}__overlay.jpg", f"{stem}__evidence.jpg", f"{stem}.json"
            write_image(out_dir / ov_name, overlay, cfg.jpeg_quality)
            ev = draw_evidence(photo, render_al, stencil_al, results)
            ev_path = out_dir / ev_name
            if ev is not None:
                write_image(ev_path, ev, cfg.jpeg_quality)
            elif ev_path.exists():
                ev_path.unlink()  # stale sheet from an earlier run
            write_json(out_dir / js_name, case.name, photo_path.name, results, info, cfg.to_dict())
        except Exception as e:  # one bad photo must not abort the case
            msg = _err_text(e)
            print(f"\n[ERROR] {case.name} | {photo_path.name}: {msg}")
            run.entries.append(PhotoEntry(case.name, photo_path.name, "ERROR", error=msg))
            run.n_failed += 1
            continue

        run.rows += result_rows(case.name, photo_path.name, results)
        run.entries.append(make_entry(case.name, photo_path.name, results, overlay, ov_name,
                                      ev_name if ev is not None else None, js_name))
        s = summarise(results)
        run.n_missing += s[MISSING]
        run.n_ok += 1
        if not quiet:
            _print_photo(case.name, photo_path.name, results, s, info)
    return run


def _write_outputs(out: Path, rows: list, entries: list, title: str) -> None:
    write_csv(out / "summary.csv", rows)
    write_index(out / "index.html", entries, title)


def _exit_code(a, n_ok: int, n_missing: int) -> int:
    if n_ok == 0:
        return 1
    return 2 if (a.fail_on_missing and n_missing) else 0


def _print_photo(case_name, photo_name, results, s, info):
    flag = "FAIL" if s[MISSING] else ("CHECK" if s[UNCERTAIN] else "OK")
    ga = info.get("global_align", {})
    ga_txt = f"align dx={ga.get('dx', 0):+.1f} dy={ga.get('dy', 0):+.1f}" if ga.get("applied") else "align: none"
    ref = info.get("reference")
    if ref:
        ga_txt += f", ref {ref['photo']}" + ("" if ref.get("applied") else f" not used: {ref.get('reason')}")
    print(f"\n[{flag}] {case_name} | {photo_name}   missing={s[MISSING]} uncertain={s[UNCERTAIN]} "
          f"present={s['PRESENT']} not_visible={s['NOT_VISIBLE']}   ({ga_txt}, {info.get('seconds', 0)}s)")
    for r in results:
        if r.status in (MISSING, UNCERTAIN):
            peer = "  peer-outlier" if r.features.get("peer_outlier") else ""
            ref_sim = f" ref={r.features['ref_similarity']:.2f}" if "ref_similarity" in r.features else ""
            ref_flag = "  ref-differs" if r.features.get("ref_flag") else ""
            print(f"    {r.status:9s} id={r.stencil:<4d} {r.name:40s} score={r.score:.2f} "
                  f"outline={r.features.get('outline_recall', 0):.2f}{ref_sim}{peer}{ref_flag}")


def cmd_check(a) -> int:
    cfg = Config.load(a.config)
    case = Case(a.name or Path(a.render).stem, Path(a.render), Path(a.mask), Path(a.labels), [Path(p) for p in a.photo])
    out = Path(a.out)
    run = run_case(case, out, cfg, a.quiet, reference_for(case, cfg, a.reference))
    _write_outputs(out, run.rows, run.entries, f"cadcheck: {case.name}")
    failed = f", {run.n_failed} photo(s) failed" if run.n_failed else ""
    print(f"\nChecked {run.n_ok} photo(s){failed}, missing parts: {run.n_missing}.  "
          f"Reports written to {out.resolve()} (open index.html)")
    return _exit_code(a, run.n_ok, run.n_missing)


def cmd_batch(a) -> int:
    cfg = Config.load(a.config)
    if not Path(a.folder).is_dir():
        print(f"error: {a.folder} is not a folder", file=sys.stderr)
        return 1
    cases = discover_cases(a.folder)
    if not cases:
        print(f"No cases found in {a.folder}. Expected FG_XX.png + Mask_XX*.bmp + *.json + BG_XX*.png per folder.")
        return 1
    print(f"Found {len(cases)} case(s): " + ", ".join(f"{c.name} ({len(c.photos)} photo(s))" for c in cases))
    out = Path(a.out)
    rows, entries = [], []
    n_ok = n_failed = total_missing = 0
    for c in cases:
        run = run_case(c, out, cfg, a.quiet, reference_for(c, cfg))
        rows += run.rows
        entries += run.entries
        n_ok += run.n_ok
        n_failed += run.n_failed
        total_missing += run.n_missing
    _write_outputs(out, rows, entries, f"cadcheck: {Path(a.folder).resolve().name}")
    failed = f", {n_failed} photo(s) failed" if n_failed else ""
    print(f"\nChecked {n_ok} photo(s){failed}. Total missing parts: {total_missing}.  "
          f"Reports written to {out.resolve()} (open index.html)")
    if n_ok == 0:
        print("error: no photo could be checked", file=sys.stderr)
    return _exit_code(a, n_ok, total_missing)


def cmd_mask_info(a) -> int:
    parts = load_labels(a.labels)
    raw = read_image(a.mask, cv2.IMREAD_UNCHANGED)
    stencil, info = decode_stencil(raw, set(parts))
    print(f"mask {a.mask}: shape {info['raw_shape']} {info['raw_dtype']}")
    print(f"ids read from: {info['encoding']}" + (f" (divided by {info['divisor']})" if info["divisor"] > 1 else ""))
    print(f"mask ids found in the JSON: {info['match']:.0%}")
    if info["ids_not_in_json"]:
        print(f"ids in the mask but not in the JSON: {info['ids_not_in_json']}")
    if info["json_ids_not_in_mask"]:
        print(f"JSON ids not in the mask (hidden in this view): {info['json_ids_not_in_mask']}")
    from .inspect import part_stats
    print(f"\n{'id':>5}  {'category':9s} {'area_px':>9}  {'bbox x,y,w,h':22s} name")
    for sv, g in sorted(part_stats(stencil).items()):
        p = parts.get(sv)
        bbox = f"{g.x0},{g.y0},{g.x1 - g.x0},{g.y1 - g.y0}"
        print(f"{sv:>5}  {(p.category if p else '?'):9s} {g.area:>9}  {bbox:22s} {p.name if p else '(not in JSON)'}")
    return 0


def cmd_tune(a) -> int:
    from .tune import tune
    print(tune(a.summary, a.truth, a.unlisted))
    return 0


def cmd_init_config(a) -> int:
    text = json.dumps(Config().to_dict(), indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {a.out}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cadcheck",
        description="Check an assembly photo against its CAD render: which parts are present / missing.",
    )
    p.add_argument("--version", action="version", version=f"cadcheck {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="cadcheck_out", help="output folder (default: cadcheck_out)")
    common.add_argument("--config", help="JSON config file (see `cadcheck init-config`)")
    common.add_argument("--fail-on-missing", action="store_true", help="exit with code 2 if any part is MISSING")
    common.add_argument("--quiet", action="store_true", help="only print the final line")

    c = sub.add_parser("check", parents=[common], help="check one render against one or more photos")
    c.add_argument("--render", required=True, help="CAD render aligned to the photo (FG_00.png)")
    c.add_argument("--mask", required=True, help="stencil mask (Mask_00_00.bmp)")
    c.add_argument("--labels", required=True, help="stencil-value -> part-name JSON (0000.json)")
    c.add_argument("--photo", required=True, nargs="+", help="photo(s) to check (BG_00.png ...)")
    c.add_argument("--name", help="case name used in reports")
    c.add_argument("--reference", help="known-good photo from the same fixed camera; parts that look different "
                                       "from it are moved down one level (overrides config reference_photo)")
    c.set_defaults(func=cmd_check)

    b = sub.add_parser("batch", parents=[common], help="check every case found in a dataset folder")
    b.add_argument("folder", help="folder like AI_sample_CAD (searched recursively)")
    b.set_defaults(func=cmd_batch)

    t = sub.add_parser("tune", help="suggest thresholds from a summary.csv and a ground-truth CSV")
    t.add_argument("--summary", required=True, help="summary.csv written by check/batch")
    t.add_argument("--truth", required=True, help="CSV with columns photo,stencil,expected")
    t.add_argument("--unlisted", choices=["present", "skip"], default="present",
                   help="how to treat parts missing from the truth CSV (default: present)")
    t.set_defaults(func=cmd_tune)

    m = sub.add_parser("mask-info", help="show how a mask decodes: channel/packing, ids vs JSON, area and bbox per id")
    m.add_argument("--mask", required=True, help="stencil mask (Mask_00_00.bmp)")
    m.add_argument("--labels", required=True, help="stencil-value -> part-name JSON (0000.json)")
    m.set_defaults(func=cmd_mask_info)

    i = sub.add_parser("init-config", help="print (or write) the default config JSON")
    i.add_argument("--out", help="write to this file instead of printing")
    i.set_defaults(func=cmd_init_config)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    warnings.simplefilter("always")
    warnings.formatwarning = lambda msg, *a, **k: f"warning: {msg}\n"
    try:
        return args.func(args)
    except INPUT_ERRORS as e:
        print(f"error: {_err_text(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
