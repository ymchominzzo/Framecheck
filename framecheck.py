"""framecheck — post-generation pixel inspection for generated images.

framecheck measures a finished image file against a declared spec.
It is the measurement layer only:

- stillframe = spec engine (declares what an image should be, pre-generation)
- canvaslint = declaration lint (checks the prompt/spec itself)
- framecheck = pixel inspection after generation (this module)

Only measurable properties are judged: colour distribution, pixel identity
inside a protected region, OCR text equality, resolution/aspect, and mean
colour drift. Mood, intent, composition quality and aesthetics are NOT
measured here; claiming otherwise would be false precision.

OCR itself is an external dependency (tesseract CLI). This module implements
the string-comparison judgement; if no OCR engine is installed,
``ocr_image`` reports ``{"available": False, ...}`` instead of guessing.

Every check result carries the common verdict/1 fields
``{schema: "verdict/1", tool: "framecheck", passed,
lint: [{rule, ok, severity, detail}], errors, warnings}`` merged with
the check-specific measured fields (existing fields are kept, e.g.
the legacy string ``verdict``). Severity follows SARIF 2.1.0
``level`` (error|warning|note|none); "warn" is never emitted.
Declared palettes use the canonical form
``[{name?, hex: "#RRGGBB", share, colorspace?}]`` (CSS Color 4 hex,
sRGB; ``colorspace`` defaults to "srgb" and is a declared name
string — "unknown" stays explicit, is never guessed, and draws a
warning because no conversion is performed). A name-only entry has
no hex and is rejected: hex is required at this layer.

Library + CLI. CLI prints one JSON object to stdout.
Exit codes: 0 = pass / measured, 1 = check failed (regeneration candidate),
2 = usage, I/O, or OCR-unavailable error.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

__all__ = [
    "extract_palette",
    "palette_check",
    "label_identity",
    "compare_text",
    "ocr_image",
    "check_dimensions",
    "color_drift",
    "mean_color",
    "parse_hex",
    "parse_aspect",
    "main",
]

# Default thresholds. These are ASSUMED starting values, not measured
# standards; tune them per product and record the basis when you do.
DEFAULT_PALETTE_TOLERANCE = 0.15   # total-variation distance, assumed value
DEFAULT_LABEL_THRESHOLD = 0.99     # exact-pixel match rate, assumed value
DEFAULT_DRIFT_THRESHOLD = 10.0     # mean-colour Euclidean distance (0-255), assumed
DEFAULT_ASPECT_TOLERANCE = 0.01    # relative aspect error, assumed value
DEFAULT_QUANTIZE_BITS = 4          # bits kept per channel (16 levels/channel)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _load_rgb(source) -> Image.Image:
    """Accept a path or a PIL Image; return an RGB copy."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    with Image.open(source) as im:
        return im.convert("RGB")


def parse_hex(value: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' (or 'RRGGBB', '#RGB') into an (r, g, b) tuple."""
    s = str(value).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise ValueError(f"invalid hex colour: {value!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(round(c)) for c in rgb))


def _with_verdict(result, rule, detail, extra_lint=()):
    """Merge common verdict/1 fields into a check result dict."""
    passed = bool(result.get("passed", True))
    lint = [{"rule": rule, "ok": passed, "severity": "error",
             "detail": detail}] + list(extra_lint)
    result.update({
        "schema": "verdict/1", "tool": "framecheck",
        "lint": lint,
        "errors": [i for i in lint
                   if not i["ok"] and i["severity"] == "error"],
        "warnings": [i for i in lint
                     if not i["ok"] and i["severity"] == "warning"],
    })
    return result


def parse_aspect(value) -> float:
    """Parse an aspect ratio given as float, '16:9', or '16/9'."""
    if isinstance(value, (int, float)):
        ratio = float(value)
    else:
        s = str(value).strip()
        m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*[:/]\s*([0-9]*\.?[0-9]+)", s)
        if m:
            ratio = float(m.group(1)) / float(m.group(2))
        else:
            ratio = float(s)  # raises ValueError on garbage
    if ratio <= 0:
        raise ValueError(f"aspect ratio must be positive: {value!r}")
    return ratio


def _bucket(rgb, bits: int) -> tuple[int, int, int]:
    shift = 8 - bits
    return (rgb[0] >> shift, rgb[1] >> shift, rgb[2] >> shift)


def _bucket_representative(bucket, bits: int) -> tuple[int, int, int]:
    shift = 8 - bits
    half = 1 << (shift - 1) if shift > 0 else 0
    return tuple(min(255, (v << shift) + half) for v in bucket)


def _distribution(img: Image.Image, bits: int) -> dict:
    """Quantized colour histogram: {bucket: share} over all pixels."""
    shift = 8 - bits
    counts: Counter = Counter()
    for r, g, b in img.getdata():
        counts[(r >> shift, g >> shift, b >> shift)] += 1
    total = sum(counts.values())
    return {bucket: count / total for bucket, count in counts.items()}, counts, total


# --------------------------------------------------------------------------
# 1. palette extraction + declared-palette deviation
# --------------------------------------------------------------------------

def extract_palette(source, top_n: int = 8, bits: int = DEFAULT_QUANTIZE_BITS) -> dict:
    """Extract the dominant colours of an image by quantized histogram.

    Each channel is quantized to ``bits`` bits (default 4 = 16 levels), pixels
    are counted per bucket, and the top ``top_n`` buckets are reported with
    their share of all pixels. The reported RGB is the bucket centre, not a
    pixel-exact colour.
    """
    if not 1 <= bits <= 8:
        raise ValueError("bits must be between 1 and 8")
    img = _load_rgb(source)
    dist, counts, total = _distribution(img, bits)
    ranked = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
    colours = []
    for bucket, share in ranked[:top_n]:
        rep = _bucket_representative(bucket, bits)
        colours.append({
            "rgb": list(rep),
            "hex": _to_hex(rep),
            "share": round(share, 6),
            "count": counts[bucket],
        })
    return _with_verdict({
        "check": "palette_extract",
        "width": img.width,
        "height": img.height,
        "total_pixels": total,
        "quantize_bits": bits,
        "bucket_count": len(dist),
        "top_colours": colours,
        "palette": [{"hex": c["hex"], "share": c["share"],
                     "colorspace": "srgb"} for c in colours],
        "top_share_sum": round(sum(c["share"] for c in colours), 6),
        "passed": True,
        "verdict": "measured_only",
    }, "palette_extract",
        "measured %d colour bucket(s); top %d reported"
        % (len(dist), len(colours)))


def _declared_distribution(declared, bits: int) -> tuple[dict, float]:
    """Map a declared palette onto quantized buckets.

    ``declared`` is the canonical palette
    ``[{name?, hex: "#RRGGBB", share, colorspace?}]`` (legacy
    ``{"rgb": [r, g, b], "share": 0.5}`` dicts and ``(colour, share)``
    pairs are also accepted). ``colorspace`` defaults to "srgb".
    Shares are normalised to sum to 1; the raw sum and the set of
    declared colour spaces are returned alongside the distribution.
    """
    if not declared:
        raise ValueError("declared palette is empty")
    dist: dict = {}
    raw_sum = 0.0
    colorspaces = set()
    for entry in declared:
        if isinstance(entry, dict):
            share = float(entry["share"])
            colorspaces.add(str(entry.get("colorspace", "srgb")).lower())
            if "hex" in entry and entry["hex"]:
                rgb = parse_hex(entry["hex"])
            elif "rgb" in entry:
                rgb = tuple(int(c) for c in entry["rgb"])
            else:
                raise ValueError(
                    "declared palette entry has no hex; hex=#RRGGBB is "
                    f"required to check pixels (name-only is not enough): {entry!r}")
        else:
            colour, share = entry
            share = float(share)
            rgb = parse_hex(colour) if isinstance(colour, str) else tuple(int(c) for c in colour)
        if share < 0:
            raise ValueError(f"declared share must be >= 0: {entry!r}")
        if len(rgb) != 3 or any(c < 0 or c > 255 for c in rgb):
            raise ValueError(f"declared colour out of range: {entry!r}")
        raw_sum += share
        bucket = _bucket(rgb, bits)
        dist[bucket] = dist.get(bucket, 0.0) + share
    if raw_sum <= 0:
        raise ValueError("declared palette shares sum to zero")
    return {b: s / raw_sum for b, s in dist.items()}, raw_sum, colorspaces


def palette_check(source, declared, tolerance: float = DEFAULT_PALETTE_TOLERANCE,
                  bits: int = DEFAULT_QUANTIZE_BITS, top_n: int = 8) -> dict:
    """Compare an image's colour distribution with a declared palette.

    Deviation is the total-variation distance over quantized buckets:
    ``0.5 * sum(|observed_share - declared_share|)``, in [0, 1].
    If it exceeds ``tolerance`` (default 0.15, an assumed value, not a
    measured standard) the image is flagged as a regeneration candidate.
    """
    if not 1 <= bits <= 8:
        raise ValueError("bits must be between 1 and 8")
    img = _load_rgb(source)
    observed, counts, total = _distribution(img, bits)
    declared_dist, raw_sum, colorspaces = _declared_distribution(declared, bits)

    buckets = set(observed) | set(declared_dist)
    tvd = 0.5 * sum(abs(observed.get(b, 0.0) - declared_dist.get(b, 0.0)) for b in buckets)
    passed = tvd <= tolerance

    ranked = sorted(observed.items(), key=lambda kv: (-kv[1], kv[0]))
    top = []
    for bucket, share in ranked[:top_n]:
        rep = _bucket_representative(bucket, bits)
        top.append({"rgb": list(rep), "hex": _to_hex(rep),
                    "share": round(share, 6), "count": counts[bucket]})
    declared_out = []
    for bucket, share in sorted(declared_dist.items(), key=lambda kv: (-kv[1], kv[0])):
        rep = _bucket_representative(bucket, bits)
        declared_out.append({"rgb": list(rep), "hex": _to_hex(rep),
                             "share": round(share, 6),
                             "observed_share": round(observed.get(bucket, 0.0), 6)})

    extra_lint = []
    non_srgb = sorted(c for c in colorspaces if c != "srgb")
    if non_srgb:
        extra_lint.append({
            "rule": "palette_colorspace", "ok": False,
            "severity": "warning",
            "detail": "declared colorspace(s) %s are not srgb; no "
                      "conversion performed, hex measured as sRGB "
                      "pixels" % ", ".join(non_srgb)})
    return _with_verdict({
        "check": "palette",
        "width": img.width,
        "height": img.height,
        "quantize_bits": bits,
        "observed_top_colours": top,
        "declared_palette": declared_out,
        "declared_share_raw_sum": round(raw_sum, 6),
        "total_variation_distance": round(tvd, 6),
        "tolerance": tolerance,
        "tolerance_basis": "assumed default value, not a measured standard",
        "declared_colorspaces": sorted(colorspaces),
        "passed": passed,
        "verdict": "pass" if passed else "regenerate_candidate",
    }, "palette",
        "total_variation_distance %.6f vs tolerance %g"
        % (tvd, tolerance), extra_lint)


# --------------------------------------------------------------------------
# 2. label pixel identity inside a protected bbox
# --------------------------------------------------------------------------

def label_identity(source_a, source_b, bbox,
                   threshold: float = DEFAULT_LABEL_THRESHOLD,
                   channel_tolerance: int = 0) -> dict:
    """Pixel identity of two images inside a protected bounding box.

    ``bbox`` is ``(x0, y0, x1, y1)`` with exclusive x1/y1 (PIL crop style).
    A pixel counts as matching when every channel differs by at most
    ``channel_tolerance`` (default 0 = exact). ``passed`` when the match
    rate is at least ``threshold`` (default 0.99, an assumed value).

    Use case: a product label / logo region that generation must not alter.
    """
    if len(bbox) != 4:
        raise ValueError("bbox must be (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (int(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"bbox is empty: {bbox!r}")
    img_a, img_b = _load_rgb(source_a), _load_rgb(source_b)
    for name, img in (("a", img_a), ("b", img_b)):
        if x0 < 0 or y0 < 0 or x1 > img.width or y1 > img.height:
            raise ValueError(
                f"bbox {bbox!r} is outside image {name} ({img.width}x{img.height})")

    crop_a = img_a.crop((x0, y0, x1, y1))
    crop_b = img_b.crop((x0, y0, x1, y1))
    pixels_a, pixels_b = list(crop_a.getdata()), list(crop_b.getdata())
    total = len(pixels_a)
    matching = 0
    abs_diff_sum = 0
    max_channel_diff = 0
    for pa, pb in zip(pixels_a, pixels_b):
        diffs = (abs(pa[0] - pb[0]), abs(pa[1] - pb[1]), abs(pa[2] - pb[2]))
        abs_diff_sum += sum(diffs)
        max_channel_diff = max(max_channel_diff, *diffs)
        if max(diffs) <= channel_tolerance:
            matching += 1
    match_rate = matching / total if total else 0.0
    passed = match_rate >= threshold
    return _with_verdict({
        "check": "label_identity",
        "bbox": [x0, y0, x1, y1],
        "region_pixels": total,
        "matching_pixels": matching,
        "match_rate": round(match_rate, 6),
        "mean_abs_channel_diff": round(abs_diff_sum / (total * 3), 6) if total else 0.0,
        "max_channel_diff": max_channel_diff,
        "channel_tolerance": channel_tolerance,
        "threshold": threshold,
        "threshold_basis": "assumed default value, not a measured standard",
        "passed": passed,
        "verdict": "pass" if passed else "label_altered",
    }, "label_identity",
        "match_rate %.6f vs threshold %g" % (match_rate, threshold))


# --------------------------------------------------------------------------
# 3. OCR text comparison (judgement) + OCR engine hook (external)
# --------------------------------------------------------------------------

def _normalize_text(text) -> str:
    """Collapse all whitespace runs to one space, trim, case-fold."""
    return " ".join(str(text).split()).casefold()


def compare_text(expected, observed) -> dict:
    """Compare expected vs OCR-observed text after normalisation.

    Normalisation: whitespace collapsed, leading/trailing space removed,
    case-folded. Punctuation and characters themselves are NOT normalised,
    so a changed letter or digit is reported as a difference.
    """
    exp_n = _normalize_text(expected)
    obs_n = _normalize_text(observed)
    match = exp_n == obs_n
    diff = []
    if not match:
        matcher = difflib.SequenceMatcher(a=exp_n, b=obs_n, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                diff.append({
                    "op": tag,
                    "expected_span": [i1, i2],
                    "observed_span": [j1, j2],
                    "expected_text": exp_n[i1:i2],
                    "observed_text": obs_n[j1:j2],
                })
        similarity = round(matcher.ratio(), 6)
    else:
        similarity = 1.0
    return _with_verdict({
        "check": "ocr_text",
        "match": match,
        "passed": match,
        "expected": str(expected),
        "observed": str(observed),
        "expected_normalized": exp_n,
        "observed_normalized": obs_n,
        "similarity": similarity,
        "diff": diff,
        "verdict": "pass" if match else "text_mismatch",
    }, "ocr_text", "normalised text %s" % ("matches" if match else "differs"))


def ocr_image(path, lang: str | None = None) -> dict:
    """Run OCR on an image via the external tesseract CLI, if installed.

    Returns ``{"available": False, ...}`` when tesseract is not on PATH.
    This is deliberate: framecheck does not bundle an OCR engine and must
    not fabricate recognised text. Feed the returned text to
    :func:`compare_text` for the judgement.
    """
    exe = shutil.which("tesseract")
    if exe is None:
        return {
            "check": "ocr",
            "available": False,
            "engine": None,
            "text": None,
            "reason": "tesseract executable not found on PATH; "
                      "OCR is an external dependency and no text was recognised",
        }
    cmd = [exe, str(path), "stdout"]
    if lang:
        cmd += ["-l", lang]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return {
            "check": "ocr",
            "available": True,
            "engine": "tesseract",
            "text": None,
            "error": proc.stderr.strip() or f"tesseract exited {proc.returncode}",
        }
    return {
        "check": "ocr",
        "available": True,
        "engine": "tesseract",
        "text": proc.stdout.strip(),
    }


# --------------------------------------------------------------------------
# 4. resolution / aspect measurement
# --------------------------------------------------------------------------

def check_dimensions(source, expected_width=None, expected_height=None,
                     expected_aspect=None,
                     aspect_tolerance: float = DEFAULT_ASPECT_TOLERANCE) -> dict:
    """Measure width/height/aspect and compare with declared values.

    Any of the expected values may be omitted; omitted ones are measured
    only. ``expected_aspect`` accepts a float or '16:9' / '16/9' and is
    judged by relative error <= ``aspect_tolerance`` (default 0.01, assumed).
    Width/height are exact.
    """
    img = _load_rgb(source)
    width, height = img.width, img.height
    aspect = width / height if height else float("inf")
    checks = {}
    if expected_width is not None:
        checks["width"] = {"expected": int(expected_width), "observed": width,
                           "passed": width == int(expected_width)}
    if expected_height is not None:
        checks["height"] = {"expected": int(expected_height), "observed": height,
                            "passed": height == int(expected_height)}
    if expected_aspect is not None:
        exp_aspect = parse_aspect(expected_aspect)
        rel_error = abs(aspect - exp_aspect) / exp_aspect
        checks["aspect"] = {
            "expected": round(exp_aspect, 6),
            "observed": round(aspect, 6),
            "relative_error": round(rel_error, 6),
            "tolerance": aspect_tolerance,
            "tolerance_basis": "assumed default value, not a measured standard",
            "passed": rel_error <= aspect_tolerance,
        }
    if checks:
        passed = all(c["passed"] for c in checks.values())
        verdict = "pass" if passed else "dimension_mismatch"
    else:
        passed = True
        verdict = "measured_only"
    return _with_verdict({
        "check": "dimensions",
        "width": width,
        "height": height,
        "aspect": round(aspect, 6),
        "checks": checks,
        "passed": passed,
        "verdict": verdict,
    }, "dimensions", "%dx%d aspect %.6f" % (width, height, aspect))


# --------------------------------------------------------------------------
# 5. colour drift between two images (upscale inspection)
# --------------------------------------------------------------------------

def mean_color(source) -> dict:
    """Mean RGB colour over all pixels."""
    img = _load_rgb(source)
    pixels = list(img.getdata())
    n = len(pixels)
    mean = [sum(p[c] for p in pixels) / n for c in range(3)]
    return {"rgb": [round(v, 4) for v in mean], "hex": _to_hex(mean),
            "width": img.width, "height": img.height, "total_pixels": n}


def color_drift(source_a, source_b,
                threshold: float = DEFAULT_DRIFT_THRESHOLD) -> dict:
    """Mean-colour difference between two images.

    Intended for upscale inspection: the upscaled result should keep the
    source's overall colour. Distance is Euclidean in RGB space (0-255 per
    channel); ``passed`` when distance <= ``threshold`` (default 10.0,
    an assumed value). Sizes may differ; only means are compared, so this
    says nothing about detail, seams, or sharpness.
    """
    a, b = mean_color(source_a), mean_color(source_b)
    diff = [round(b["rgb"][c] - a["rgb"][c], 4) for c in range(3)]
    distance = math.sqrt(sum(d * d for d in diff))
    passed = distance <= threshold
    return _with_verdict({
        "check": "color_drift",
        "mean_a": a,
        "mean_b": b,
        "diff_rgb": diff,
        "distance": round(distance, 6),
        "mean_abs_channel_diff": round(sum(abs(d) for d in diff) / 3, 6),
        "threshold": threshold,
        "threshold_basis": "assumed default value, not a measured standard",
        "passed": passed,
        "verdict": "pass" if passed else "colour_drift",
    }, "color_drift",
        "mean-colour distance %.6f vs threshold %g" % (distance, threshold))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_bbox(text: str):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be 'x0,y0,x1,y1'")
    return tuple(int(p) for p in parts)


def _load_declared(args):
    if args.declared_file:
        return json.loads(Path(args.declared_file).read_text(encoding="utf-8"))
    if args.declared_json:
        return json.loads(args.declared_json)
    raise ValueError("palette check needs --declared-json or --declared-file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framecheck",
        description="Post-generation pixel inspection: palette, label identity, "
                    "OCR text, dimensions, colour drift. Prints JSON.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("palette", help="palette extraction, or declared-palette check")
    p.add_argument("image")
    p.add_argument("--declared-json",
                   help='e.g. \'[{"hex":"#FF0000","share":0.5},{"hex":"#0000FF","share":0.5}]\'')
    p.add_argument("--declared-file", help="JSON file with the declared palette")
    p.add_argument("--tolerance", type=float, default=DEFAULT_PALETTE_TOLERANCE,
                   help="total-variation tolerance (default 0.15, assumed value)")
    p.add_argument("--bits", type=int, default=DEFAULT_QUANTIZE_BITS)
    p.add_argument("--top", type=int, default=8)

    p = sub.add_parser("label", help="pixel identity inside a protected bbox")
    p.add_argument("image_a")
    p.add_argument("image_b")
    p.add_argument("--bbox", required=True, help="x0,y0,x1,y1 (x1/y1 exclusive)")
    p.add_argument("--threshold", type=float, default=DEFAULT_LABEL_THRESHOLD)
    p.add_argument("--channel-tolerance", type=int, default=0)

    p = sub.add_parser("text", help="compare expected vs observed (OCR) text")
    p.add_argument("--expected", required=True)
    p.add_argument("--observed", required=True)

    p = sub.add_parser("ocr", help="OCR an image (external tesseract); "
                                   "optionally compare with --expected")
    p.add_argument("image")
    p.add_argument("--expected", default=None)
    p.add_argument("--lang", default=None)

    p = sub.add_parser("dimensions", help="measure/compare width, height, aspect")
    p.add_argument("image")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--aspect", default=None, help="float or '16:9'")
    p.add_argument("--aspect-tolerance", type=float, default=DEFAULT_ASPECT_TOLERANCE)

    p = sub.add_parser("drift", help="mean-colour drift between two images")
    p.add_argument("image_a")
    p.add_argument("image_b")
    p.add_argument("--threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "palette":
            if args.declared_json or args.declared_file:
                result = palette_check(args.image, _load_declared(args),
                                       tolerance=args.tolerance, bits=args.bits,
                                       top_n=args.top)
            else:
                result = extract_palette(args.image, top_n=args.top,
                                         bits=args.bits)
        elif args.command == "label":
            result = label_identity(args.image_a, args.image_b, _parse_bbox(args.bbox),
                                    threshold=args.threshold,
                                    channel_tolerance=args.channel_tolerance)
        elif args.command == "text":
            result = compare_text(args.expected, args.observed)
        elif args.command == "ocr":
            result = ocr_image(args.image, lang=args.lang)
            if not result["available"] or result.get("text") is None:
                result.setdefault("passed", False)
                _with_verdict(result, "ocr",
                              result.get("reason") or result.get("error")
                              or "OCR unavailable")
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 2
            if args.expected is not None:
                result = {**result, "comparison": compare_text(args.expected, result["text"])}
                result["passed"] = result["comparison"]["passed"]
                result["verdict"] = result["comparison"]["verdict"]
            else:
                result["passed"] = True
                result["verdict"] = "measured_only"
        elif args.command == "dimensions":
            result = check_dimensions(args.image, expected_width=args.width,
                                      expected_height=args.height,
                                      expected_aspect=args.aspect,
                                      aspect_tolerance=args.aspect_tolerance)
        elif args.command == "drift":
            result = color_drift(args.image_a, args.image_b, threshold=args.threshold)
        else:  # pragma: no cover - argparse enforces the set
            raise ValueError(f"unknown command: {args.command}")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = _with_verdict(
            {"error": str(exc), "passed": False, "verdict": "error"},
            "framecheck", str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2
    if "schema" not in result:  # ocr success path
        _with_verdict(result, "ocr", "OCR text recognised")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
