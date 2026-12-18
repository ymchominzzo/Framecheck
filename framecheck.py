"""framecheck — post-generation pixel inspection for generated images.

framecheck measures a finished image file against a declared spec.
It is the measurement layer only:

- stillframe = spec engine (declares what an image should be, pre-generation)
- canvaslint = declaration lint (checks the prompt/spec itself)
- framecheck = pixel inspection after generation (this module)

Only measurable properties are judged: colour distribution, pixel identity
inside a protected region, OCR text equality, resolution/aspect, mean
colour drift, and colour-mask motion proxies (mask-to-mask contact distance,
mask intrusion into a declared bbox, declared-slot occupancy). Mood, intent,
composition quality and aesthetics are NOT measured here; claiming
otherwise would be false precision.

The motion proxies are NOT semantic detection: they measure declared
colours in declared places, nothing more. They presuppose colour separation
(the tracked thing must actually carry the declared colour, distinct from
everything else). Occlusion, motion blur, similar colours, and lighting
shifts break them. Whether contact happened at the right moment, whether an
intrusion is a real penetration, and whether the figure in a slot is the
right person are human-eye judgements. When a mask is missing or ambiguous
the verdict is ``human_review`` — never a regeneration instruction.
framecheck only detects and measures; whether to regenerate is decided by
a human or an agent after reading the result. There is no automatic
regeneration loop in this tool.

Every check accepts an optional ``trace_id`` (trace/1: a single id, or a
``"beat:..>shot:..>frame:.."`` chain string). It is echoed verbatim into
the result dict so a beat -> shot -> frame -> check chain stays linked;
framecheck does not parse or validate its contents.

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
Exit codes: 0 = pass / measured, 1 = check failed, 2 = usage, I/O, or
OCR-unavailable error, 3 = human review required (mask missing/ambiguous;
not a failure verdict and not a regeneration instruction).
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
    "color_mask",
    "blade_contact",
    "penetration_proxy",
    "formation_proxy",
    "motion_check",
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
# Motion-proxy defaults, likewise ASSUMED starting values.
DEFAULT_MASK_TOLERANCE = 32        # max per-channel |diff| to join a colour mask
DEFAULT_CONTACT_THRESHOLD_PX = 2.0 # mask gap <= this counts as contact, assumed
DEFAULT_SLOT_RADIUS_PX = 12.0      # mask pixel within this of a slot centre = occupied
DEFAULT_MAX_MASK_SHARE = 0.5       # mask covering more = ambiguous (likely background)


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


def _add_trace(result, trace_id):
    """Echo trace_id verbatim (trace/1); omitted entirely when not given."""
    if trace_id is not None:
        result["trace_id"] = trace_id
        result["trace_schema"] = "trace/1"
    return result


def _with_verdict(result, rule, detail, extra_lint=(), trace_id=None):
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
    return _add_trace(result, trace_id)


def _human_review(result, rule, reason, trace_id=None):
    """verdict/1 for 'cannot measure': warning lint, no error, no regen call.

    ``passed`` is False (nothing was verified) but ``errors`` stays empty and
    the verdict is ``human_review``: a missing/ambiguous mask must not be
    read as a failed check or a regeneration candidate.
    """
    lint = [
        {"rule": rule, "ok": False, "severity": "warning", "detail": reason},
        {"rule": "human_review_required", "ok": False, "severity": "warning",
         "detail": "mask missing or ambiguous; a human must look at this "
                   "frame before any pass/fail or regeneration decision"},
    ]
    result.update({
        "schema": "verdict/1", "tool": "framecheck",
        "passed": False, "verdict": "human_review",
        "human_review_reason": reason,
        "lint": lint, "errors": [], "warnings": list(lint),
    })
    return _add_trace(result, trace_id)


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

def extract_palette(source, top_n: int = 8, bits: int = DEFAULT_QUANTIZE_BITS,
                    trace_id=None) -> dict:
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
        % (len(dist), len(colours)), trace_id=trace_id)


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
                  bits: int = DEFAULT_QUANTIZE_BITS, top_n: int = 8,
                  trace_id=None) -> dict:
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
        % (tvd, tolerance), extra_lint, trace_id=trace_id)


# --------------------------------------------------------------------------
# 2. label pixel identity inside a protected bbox
# --------------------------------------------------------------------------

def label_identity(source_a, source_b, bbox,
                   threshold: float = DEFAULT_LABEL_THRESHOLD,
                   channel_tolerance: int = 0, trace_id=None) -> dict:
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
        "match_rate %.6f vs threshold %g" % (match_rate, threshold),
        trace_id=trace_id)


# --------------------------------------------------------------------------
# 3. OCR text comparison (judgement) + OCR engine hook (external)
# --------------------------------------------------------------------------

def _normalize_text(text) -> str:
    """Collapse all whitespace runs to one space, trim, case-fold."""
    return " ".join(str(text).split()).casefold()


def compare_text(expected, observed, trace_id=None) -> dict:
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
    }, "ocr_text", "normalised text %s" % ("matches" if match else "differs"),
        trace_id=trace_id)


def ocr_image(path, lang: str | None = None, trace_id=None) -> dict:
    """Run OCR on an image via the external tesseract CLI, if installed.

    Returns ``{"available": False, ...}`` when tesseract is not on PATH.
    This is deliberate: framecheck does not bundle an OCR engine and must
    not fabricate recognised text. Feed the returned text to
    :func:`compare_text` for the judgement.
    """
    exe = shutil.which("tesseract")
    if exe is None:
        return _add_trace({
            "check": "ocr",
            "available": False,
            "engine": None,
            "text": None,
            "reason": "tesseract executable not found on PATH; "
                      "OCR is an external dependency and no text was recognised",
        }, trace_id)
    cmd = [exe, str(path), "stdout"]
    if lang:
        cmd += ["-l", lang]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return _add_trace({
            "check": "ocr",
            "available": True,
            "engine": "tesseract",
            "text": None,
            "error": proc.stderr.strip() or f"tesseract exited {proc.returncode}",
        }, trace_id)
    return _add_trace({
        "check": "ocr",
        "available": True,
        "engine": "tesseract",
        "text": proc.stdout.strip(),
    }, trace_id)


# --------------------------------------------------------------------------
# 4. resolution / aspect measurement
# --------------------------------------------------------------------------

def check_dimensions(source, expected_width=None, expected_height=None,
                     expected_aspect=None,
                     aspect_tolerance: float = DEFAULT_ASPECT_TOLERANCE,
                     trace_id=None) -> dict:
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
    }, "dimensions", "%dx%d aspect %.6f" % (width, height, aspect),
        trace_id=trace_id)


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
                threshold: float = DEFAULT_DRIFT_THRESHOLD,
                trace_id=None) -> dict:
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
        "mean-colour distance %.6f vs threshold %g" % (distance, threshold),
        trace_id=trace_id)


# --------------------------------------------------------------------------
# 6. colour-mask motion proxies (post-generation contact / intrusion / slots)
#
# These measure declared colours in declared places. They are NOT semantic
# blade/body/person detection: colour separation is a precondition, and
# occlusion, motion blur, similar colours, or lighting shifts break them.
# A missing or ambiguous mask yields verdict "human_review" (warning lint
# "human_review_required", no errors) — never a regeneration candidate.
# --------------------------------------------------------------------------

def _as_rgb(colour) -> tuple[int, int, int]:
    """Accept '#RRGGBB' or an (r, g, b) sequence; return an RGB tuple."""
    if isinstance(colour, str):
        return parse_hex(colour)
    rgb = tuple(int(c) for c in colour)
    if len(rgb) != 3 or any(c < 0 or c > 255 for c in rgb):
        raise ValueError(f"colour out of range: {colour!r}")
    return rgb


def color_mask(source, colour, tolerance: int = DEFAULT_MASK_TOLERANCE) -> dict:
    """Pixels matching a declared colour within per-channel ``tolerance``.

    Returns ``{"colour", "hex", "tolerance", "points": [(x, y), ...],
    "count", "share", "bbox", "centroid", "width", "height"}``. This is a
    colour mask, not object detection: anything else in the frame with a
    similar colour joins the mask.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    img = _load_rgb(source)
    target = _as_rgb(colour)
    tr, tg, tb = target
    points = []
    for i, (r, g, b) in enumerate(img.getdata()):
        if (abs(r - tr) <= tolerance and abs(g - tg) <= tolerance
                and abs(b - tb) <= tolerance):
            points.append((i % img.width, i // img.width))
    total = img.width * img.height
    if points:
        xs = [pt[0] for pt in points]
        ys = [pt[1] for pt in points]
        bbox = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
        centroid = [round(sum(xs) / len(xs), 4), round(sum(ys) / len(ys), 4)]
    else:
        bbox = None
        centroid = None
    return {
        "colour": list(target), "hex": _to_hex(target),
        "tolerance": tolerance, "points": points,
        "count": len(points),
        "share": round(len(points) / total, 6) if total else 0.0,
        "bbox": bbox, "centroid": centroid,
        "width": img.width, "height": img.height,
    }


def _mask_summary(mask) -> dict:
    return {k: mask[k] for k in
            ("hex", "tolerance", "count", "share", "bbox", "centroid")}


def _mask_problem(mask, name, max_mask_share):
    """Reason string if a mask cannot support a judgement, else None."""
    if mask["count"] == 0:
        return (f"{name} mask is empty: no pixel matches {mask['hex']} "
                f"within tolerance {mask['tolerance']} (colour absent, "
                "occluded, blurred, or declared colour wrong — "
                "indistinguishable from pixels alone)")
    if mask["share"] > max_mask_share:
        return (f"{name} mask covers {mask['share']:.1%} of the frame "
                f"(> max_mask_share {max_mask_share:g}): the declared "
                "colour likely matches background or other objects, so "
                "the mask is ambiguous")
    return None


def _boundary(points):
    """Mask points with a 4-neighbour outside the mask (min distance lives here)."""
    point_set = set(points)
    return [pt for pt in points
            if (pt[0] + 1, pt[1]) not in point_set
            or (pt[0] - 1, pt[1]) not in point_set
            or (pt[0], pt[1] + 1) not in point_set
            or (pt[0], pt[1] - 1) not in point_set]


def _min_distance(points_a, points_b):
    """Exact min Euclidean distance between two point sets + closest pair.

    Boundary points only (the closest pair of two disjoint filled regions
    is on their boundaries; overlapping regions share pixels, distance 0).
    Brute force for small sets, grid-bucketed expanding-ring search beyond.
    """
    set_b = set(points_b)
    shared = [pt for pt in points_a if pt in set_b]
    if shared:
        pt = min(shared)
        return 0.0, pt, pt
    bound_a, bound_b = _boundary(points_a), _boundary(points_b)
    best = (float("inf"), None, None)

    def consider(pa, pb):
        nonlocal best
        d2 = (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2
        if d2 < best[0]:
            best = (d2, pa, pb)

    if len(bound_a) * len(bound_b) <= 2_000_000:
        for pa in bound_a:
            for pb in bound_b:
                consider(pa, pb)
    else:
        cell = 16
        grid: dict = {}
        for pb in bound_b:
            grid.setdefault((pb[0] // cell, pb[1] // cell), []).append(pb)
        for pa in bound_a:
            cx, cy = pa[0] // cell, pa[1] // cell
            ring = 0
            while True:
                # Cells at Chebyshev ring r are >= (r-1)*cell px away.
                if ring > 0 and ((ring - 1) * cell) ** 2 > best[0]:
                    break
                found_any = False
                for gx in range(cx - ring, cx + ring + 1):
                    for gy in range(cy - ring, cy + ring + 1):
                        if max(abs(gx - cx), abs(gy - cy)) != ring:
                            continue
                        for pb in grid.get((gx, gy), ()):
                            found_any = True
                            consider(pa, pb)
                ring += 1
                if ring > 10000:  # pragma: no cover - B is non-empty
                    break
    return math.sqrt(best[0]), best[1], best[2]


def blade_contact(source, colour_a, colour_b,
                  tolerance: int = DEFAULT_MASK_TOLERANCE,
                  contact_threshold_px: float = DEFAULT_CONTACT_THRESHOLD_PX,
                  expect_contact: bool = True,
                  max_mask_share: float = DEFAULT_MAX_MASK_SHARE,
                  trace_id=None) -> dict:
    """Contact proxy: min distance between two declared-colour masks.

    E.g. ``colour_a`` = blade A colour, ``colour_b`` = blade B colour (or a
    guard / body colour). Reports ``min_distance_px``, the closest pair
    (``contact_point_a`` / ``contact_point_b`` / midpoint ``contact_point``),
    and ``contact`` = distance <= ``contact_threshold_px`` (default 2.0 px,
    assumed). ``passed`` follows ``expect_contact``.

    This says two colours came close in this frame. It does not say blades
    touched, that contact was at the right moment, or that the colours are
    blades at all. Empty/ambiguous masks (including declared colours too
    close to separate at this tolerance) yield ``human_review``.
    """
    img = _load_rgb(source)
    rgb_a, rgb_b = _as_rgb(colour_a), _as_rgb(colour_b)
    mask_a = color_mask(img, rgb_a, tolerance)
    mask_b = color_mask(img, rgb_b, tolerance)
    base = {
        "check": "blade_contact",
        "width": img.width, "height": img.height,
        "mask_a": _mask_summary(mask_a), "mask_b": _mask_summary(mask_b),
        "contact_threshold_px": contact_threshold_px,
        "contact_threshold_basis": "assumed default value, not a measured standard",
        "expect_contact": bool(expect_contact),
        "proxy": "colour-mask distance; not semantic blade detection",
    }
    colour_gap = max(abs(rgb_a[c] - rgb_b[c]) for c in range(3))
    if colour_gap <= 2 * tolerance:
        return _human_review(
            base, "blade_contact",
            f"declared colours {_to_hex(rgb_a)} and {_to_hex(rgb_b)} differ "
            f"by at most {colour_gap} per channel, within 2*tolerance "
            f"({2 * tolerance}): the two masks cannot be separated",
            trace_id=trace_id)
    for mask, name in ((mask_a, "colour_a"), (mask_b, "colour_b")):
        problem = _mask_problem(mask, name, max_mask_share)
        if problem:
            return _human_review(base, "blade_contact", problem,
                                 trace_id=trace_id)
    distance, point_a, point_b = _min_distance(mask_a["points"],
                                               mask_b["points"])
    contact = distance <= contact_threshold_px
    passed = contact == bool(expect_contact)
    if passed:
        verdict = "pass"
    elif expect_contact:
        verdict = "no_contact_detected"
    else:
        verdict = "unexpected_contact"
    base.update({
        "min_distance_px": round(distance, 6),
        "contact": contact,
        "contact_point_a": list(point_a),
        "contact_point_b": list(point_b),
        "contact_point": [round((point_a[0] + point_b[0]) / 2, 4),
                          round((point_a[1] + point_b[1]) / 2, 4)],
        "passed": passed, "verdict": verdict,
    })
    return _with_verdict(
        base, "blade_contact",
        "min mask distance %.3f px vs contact threshold %g px "
        "(expect_contact=%s)" % (distance, contact_threshold_px,
                                 bool(expect_contact)),
        trace_id=trace_id)


def penetration_proxy(source, attack_colour, torso_bbox,
                      tolerance: int = DEFAULT_MASK_TOLERANCE,
                      allowed_depth_px: float = 0.0,
                      max_mask_share: float = DEFAULT_MAX_MASK_SHARE,
                      trace_id=None) -> dict:
    """Penetration proxy: attack-colour intrusion into a declared torso bbox.

    ``torso_bbox`` is ``(x0, y0, x1, y1)``, x1/y1 exclusive. Depth of an
    inside pixel is its distance to the nearest bbox edge, counting the
    edge row/column as depth 1. Reports ``max_depth_px``, ``depth_ratio``
    (max depth / min(bbox width, height)), ``deepest_point``, and how much
    of the attack mask lies inside. ``passed`` when max depth <=
    ``allowed_depth_px`` (default 0: no intrusion tolerated).

    Entering the declared rectangle is all this measures. Whether the
    rectangle is the body, whether the colour is a blade, and whether the
    intrusion reads as penetration (vs. passing in front/behind) are human
    judgements. Empty/ambiguous attack mask yields ``human_review`` — an
    absent colour cannot prove "no penetration".
    """
    if len(torso_bbox) != 4:
        raise ValueError("torso_bbox must be (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (int(v) for v in torso_bbox)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"torso_bbox is empty: {torso_bbox!r}")
    img = _load_rgb(source)
    if x0 < 0 or y0 < 0 or x1 > img.width or y1 > img.height:
        raise ValueError(
            f"torso_bbox {torso_bbox!r} is outside image "
            f"({img.width}x{img.height})")
    mask = color_mask(img, attack_colour, tolerance)
    base = {
        "check": "penetration_proxy",
        "width": img.width, "height": img.height,
        "attack_mask": _mask_summary(mask),
        "torso_bbox": [x0, y0, x1, y1],
        "allowed_depth_px": allowed_depth_px,
        "proxy": "attack-colour intrusion into declared bbox; "
                 "not semantic body/blade detection",
    }
    problem = _mask_problem(mask, "attack_colour", max_mask_share)
    if problem:
        return _human_review(base, "penetration_proxy", problem,
                             trace_id=trace_id)
    inside = [(x, y) for (x, y) in mask["points"]
              if x0 <= x < x1 and y0 <= y < y1]
    max_depth = 0
    deepest = None
    for x, y in inside:
        depth = min(x - x0, x1 - 1 - x, y - y0, y1 - 1 - y) + 1
        if depth > max_depth:
            max_depth, deepest = depth, (x, y)
    passed = max_depth <= allowed_depth_px
    base.update({
        "inside_pixels": len(inside),
        "inside_share_of_mask": round(len(inside) / mask["count"], 6),
        "max_depth_px": max_depth,
        "depth_ratio": round(max_depth / min(x1 - x0, y1 - y0), 6),
        "deepest_point": list(deepest) if deepest else None,
        "passed": passed,
        "verdict": "pass" if passed else "penetration_proxy_exceeded",
    })
    return _with_verdict(
        base, "penetration_proxy",
        "max intrusion depth %d px (ratio %.6f) vs allowed %g px"
        % (max_depth, base["depth_ratio"], allowed_depth_px),
        trace_id=trace_id)


def _declared_slots(slots) -> list:
    """Normalise slots: [[x, y], ...] or a grid dict.

    Grid form: ``{"origin": [x, y], "cols": n, "rows": m, "dx": px,
    "dy": px}`` (row-major). Returns a list of (x, y) float tuples.
    """
    if isinstance(slots, dict):
        try:
            ox, oy = (float(v) for v in slots["origin"])
            cols, rows = int(slots["cols"]), int(slots["rows"])
            dx, dy = float(slots["dx"]), float(slots["dy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "grid slots need origin/cols/rows/dx/dy: %r" % (slots,)) from exc
        if cols <= 0 or rows <= 0:
            raise ValueError(f"grid cols/rows must be positive: {slots!r}")
        return [(ox + c * dx, oy + r * dy)
                for r in range(rows) for c in range(cols)]
    points = []
    for entry in slots:
        if len(entry) != 2:
            raise ValueError(f"slot must be [x, y]: {entry!r}")
        points.append((float(entry[0]), float(entry[1])))
    if not points:
        raise ValueError("slots is empty")
    return points


def formation_proxy(source, slots, occupant_colour=None,
                    background_colour=None,
                    tolerance: int = DEFAULT_MASK_TOLERANCE,
                    slot_radius_px: float = DEFAULT_SLOT_RADIUS_PX,
                    expected_count=None,
                    centroid_tolerance_px=None,
                    max_mask_share: float = DEFAULT_MAX_MASK_SHARE,
                    trace_id=None) -> dict:
    """Formation proxy: occupancy of declared slots by a declared colour.

    ``slots`` is ``[[x, y], ...]`` or a grid dict (see ``_declared_slots``).
    A slot is occupied when an occupant-mask pixel lies within
    ``slot_radius_px`` (default 12.0, assumed) of its centre. Occupant mask
    comes from ``occupant_colour`` (pixels matching it), or, if only
    ``background_colour`` is given, pixels differing from it by more than
    ``tolerance`` in some channel. With neither, there is nothing to measure
    and the verdict is ``human_review``.

    Reports per-slot occupancy, ``occupied_count`` vs ``expected_count``
    (default: all slots), missing slot indices, and the centroid of occupied
    slot centres vs the centroid of all declared slots
    (``centroid_deviation_px``). ``passed`` when occupied == expected and,
    if ``centroid_tolerance_px`` is given, deviation <= it.

    Occupancy is not identity: two figures in one slot count once, the wrong
    figure in a slot counts as occupied, and a same-coloured prop counts
    too. Who is where is a human judgement.
    """
    img = _load_rgb(source)
    centres = _declared_slots(slots)
    for x, y in centres:
        if not (0 <= x < img.width and 0 <= y < img.height):
            raise ValueError(
                f"slot centre ({x:g}, {y:g}) is outside image "
                f"({img.width}x{img.height})")
    if expected_count is None:
        expected_count = len(centres)
    base = {
        "check": "formation_proxy",
        "width": img.width, "height": img.height,
        "slots": [[x, y] for x, y in centres],
        "slot_count": len(centres),
        "expected_count": int(expected_count),
        "slot_radius_px": slot_radius_px,
        "slot_radius_basis": "assumed default value, not a measured standard",
        "proxy": "declared-colour occupancy of declared slots; "
                 "not person detection or identity",
    }
    if occupant_colour is not None:
        mask = color_mask(img, occupant_colour, tolerance)
        base["occupant_mask"] = _mask_summary(mask)
        problem = _mask_problem(mask, "occupant_colour", max_mask_share)
    elif background_colour is not None:
        bg = _as_rgb(background_colour)
        points = [(i % img.width, i // img.width)
                  for i, (r, g, b) in enumerate(img.getdata())
                  if max(abs(r - bg[0]), abs(g - bg[1]),
                         abs(b - bg[2])) > tolerance]
        mask = {"points": points, "count": len(points),
                "share": round(len(points) / (img.width * img.height), 6),
                "hex": _to_hex(bg), "tolerance": tolerance,
                "bbox": None, "centroid": None}
        base["background_colour"] = _to_hex(bg)
        base["non_background_pixels"] = len(points)
        problem = _mask_problem(mask, "non-background", max_mask_share)
    else:
        return _human_review(
            base, "formation_proxy",
            "neither occupant_colour nor background_colour declared: "
            "slot occupancy cannot be measured from pixels alone",
            trace_id=trace_id)
    if problem:
        return _human_review(base, "formation_proxy", problem,
                             trace_id=trace_id)

    # Bucket mask points so each slot only scans nearby pixels.
    cell = max(1, int(math.ceil(slot_radius_px)))
    grid: dict = {}
    for pt in mask["points"]:
        grid.setdefault((pt[0] // cell, pt[1] // cell), []).append(pt)
    radius2 = slot_radius_px ** 2
    slot_results = []
    for index, (cx, cy) in enumerate(centres):
        nearest2 = None
        gx, gy = int(cx) // cell, int(cy) // cell
        for bx in range(gx - 1, gx + 2):
            for by in range(gy - 1, gy + 2):
                for px, py in grid.get((bx, by), ()):
                    d2 = (px - cx) ** 2 + (py - cy) ** 2
                    if nearest2 is None or d2 < nearest2:
                        nearest2 = d2
        nearest = math.sqrt(nearest2) if nearest2 is not None else None
        slot_results.append({
            "index": index, "centre": [cx, cy],
            "occupied": nearest is not None and nearest2 <= radius2,
            "nearest_mask_px": round(nearest, 6) if nearest is not None else None,
        })
    occupied = [s for s in slot_results if s["occupied"]]
    missing = [s["index"] for s in slot_results if not s["occupied"]]
    declared_centroid = [round(sum(c[0] for c in centres) / len(centres), 4),
                         round(sum(c[1] for c in centres) / len(centres), 4)]
    if occupied:
        occupied_centroid = [
            round(sum(s["centre"][0] for s in occupied) / len(occupied), 4),
            round(sum(s["centre"][1] for s in occupied) / len(occupied), 4)]
        deviation = math.hypot(
            occupied_centroid[0] - declared_centroid[0],
            occupied_centroid[1] - declared_centroid[1])
    else:
        occupied_centroid = None
        deviation = None
    passed = len(occupied) == int(expected_count)
    if centroid_tolerance_px is not None:
        passed = passed and deviation is not None \
            and deviation <= centroid_tolerance_px
    base.update({
        "slot_results": slot_results,
        "occupied_count": len(occupied),
        "missing_slots": missing,
        "declared_centroid": declared_centroid,
        "occupied_centroid": occupied_centroid,
        "centroid_deviation_px": (round(deviation, 6)
                                  if deviation is not None else None),
        "centroid_tolerance_px": centroid_tolerance_px,
        "passed": passed,
        "verdict": "pass" if passed else "formation_proxy_mismatch",
    })
    return _with_verdict(
        base, "formation_proxy",
        "occupied %d/%d slots (expected %d), centroid deviation %s px"
        % (len(occupied), len(centres), int(expected_count),
           ("%.3f" % deviation) if deviation is not None else "n/a"),
        trace_id=trace_id)


def motion_check(source, spec, trace_id=None) -> dict:
    """Run any combination of the motion proxies from one declared spec.

    ``spec`` keys: ``contact`` ({colour_a, colour_b, ...blade_contact
    kwargs}), ``penetration`` ({attack_colour, torso_bbox, ...}),
    ``formation`` ({slots, occupant_colour/background_colour, ...}).
    ``trace_id`` may sit in the spec or be passed separately (argument wins).

    Aggregation: any ``human_review`` sub-result makes the whole verdict
    ``human_review`` (an unmeasurable part blocks a pass/fail call); else
    any failure fails; else pass. Sub-results keep their own verdict/1
    fields and the shared trace_id.
    """
    if not isinstance(spec, dict) or not spec:
        raise ValueError("motion spec must be a non-empty dict")
    trace_id = trace_id if trace_id is not None else spec.get("trace_id")
    runners = {"contact": blade_contact, "penetration": penetration_proxy,
               "formation": formation_proxy}
    unknown = set(spec) - set(runners) - {"trace_id"}
    if unknown:
        raise ValueError(f"unknown motion spec key(s): {sorted(unknown)}")
    results = {}
    for name, runner in runners.items():
        if name in spec:
            kwargs = dict(spec[name])
            kwargs.setdefault("trace_id", trace_id)
            results[name] = runner(source, **kwargs)
    if not results:
        raise ValueError("motion spec declares no checks")
    lint = []
    for name, res in results.items():
        for item in res["lint"]:
            lint.append({**item, "rule": f"{name}:{item['rule']}"})
    if any(res["verdict"] == "human_review" for res in results.values()):
        verdict, passed = "human_review", False
        lint.append({"rule": "human_review_required", "ok": False,
                     "severity": "warning",
                     "detail": "at least one motion proxy could not be "
                               "measured; human review before any decision"})
    elif all(res["passed"] for res in results.values()):
        verdict, passed = "pass", True
    else:
        verdict, passed = "motion_proxy_mismatch", False
    result = {
        "check": "motion",
        "results": results,
        "passed": passed, "verdict": verdict,
        "schema": "verdict/1", "tool": "framecheck",
        "lint": lint,
        "errors": [i for i in lint
                   if not i["ok"] and i["severity"] == "error"],
        "warnings": [i for i in lint
                     if not i["ok"] and i["severity"] == "warning"],
        "proxy": "colour-mask proxies only; not semantic detection",
    }
    return _add_trace(result, trace_id)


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


def _add_trace_arg(subparser):
    subparser.add_argument(
        "--trace-id", default=None,
        help="trace/1 id echoed into the result, e.g. "
             "'beat:b3>shot:s1>frame:f12' or a single id")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framecheck",
        description="Post-generation pixel inspection: palette, label identity, "
                    "OCR text, dimensions, colour drift, colour-mask motion "
                    "proxies. Prints JSON. Detection only: regeneration is "
                    "decided by a human/agent, never by this tool.")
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
    _add_trace_arg(p)

    p = sub.add_parser("label", help="pixel identity inside a protected bbox")
    p.add_argument("image_a")
    p.add_argument("image_b")
    p.add_argument("--bbox", required=True, help="x0,y0,x1,y1 (x1/y1 exclusive)")
    p.add_argument("--threshold", type=float, default=DEFAULT_LABEL_THRESHOLD)
    p.add_argument("--channel-tolerance", type=int, default=0)
    _add_trace_arg(p)

    p = sub.add_parser("text", help="compare expected vs observed (OCR) text")
    p.add_argument("--expected", required=True)
    p.add_argument("--observed", required=True)
    _add_trace_arg(p)

    p = sub.add_parser("ocr", help="OCR an image (external tesseract); "
                                   "optionally compare with --expected")
    p.add_argument("image")
    p.add_argument("--expected", default=None)
    p.add_argument("--lang", default=None)
    _add_trace_arg(p)

    p = sub.add_parser("dimensions", help="measure/compare width, height, aspect")
    p.add_argument("image")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--aspect", default=None, help="float or '16:9'")
    p.add_argument("--aspect-tolerance", type=float, default=DEFAULT_ASPECT_TOLERANCE)
    _add_trace_arg(p)

    p = sub.add_parser("drift", help="mean-colour drift between two images")
    p.add_argument("image_a")
    p.add_argument("image_b")
    p.add_argument("--threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    _add_trace_arg(p)

    p = sub.add_parser("contact", help="colour-mask contact proxy: min distance "
                                       "between two declared colours")
    p.add_argument("image")
    p.add_argument("--colour-a", required=True, help="e.g. '#FF0000' (blade A)")
    p.add_argument("--colour-b", required=True, help="e.g. '#0000FF' (blade B)")
    p.add_argument("--tolerance", type=int, default=DEFAULT_MASK_TOLERANCE)
    p.add_argument("--contact-threshold-px", type=float,
                   default=DEFAULT_CONTACT_THRESHOLD_PX)
    p.add_argument("--expect", choices=("contact", "no-contact"),
                   default="contact")
    _add_trace_arg(p)

    p = sub.add_parser("penetration", help="penetration proxy: attack-colour "
                                           "intrusion into a declared torso bbox")
    p.add_argument("image")
    p.add_argument("--attack-colour", required=True)
    p.add_argument("--torso-bbox", required=True, help="x0,y0,x1,y1 (x1/y1 exclusive)")
    p.add_argument("--tolerance", type=int, default=DEFAULT_MASK_TOLERANCE)
    p.add_argument("--allowed-depth-px", type=float, default=0.0)
    _add_trace_arg(p)

    p = sub.add_parser("formation", help="formation proxy: declared-slot occupancy")
    p.add_argument("image")
    p.add_argument("--slots-json", help="e.g. '[[20,20],[60,20],[20,60],[60,60]]'")
    p.add_argument("--grid-json",
                   help='e.g. {"origin":[20,20],"cols":2,"rows":2,"dx":40,"dy":40}')
    p.add_argument("--occupant-colour", default=None)
    p.add_argument("--background-colour", default=None)
    p.add_argument("--tolerance", type=int, default=DEFAULT_MASK_TOLERANCE)
    p.add_argument("--slot-radius-px", type=float, default=DEFAULT_SLOT_RADIUS_PX)
    p.add_argument("--expected-count", type=int, default=None)
    p.add_argument("--centroid-tolerance-px", type=float, default=None)
    _add_trace_arg(p)

    p = sub.add_parser("motion", help="combined motion proxies from a JSON spec")
    p.add_argument("image")
    p.add_argument("--spec-json", help="JSON motion spec (contact/penetration/formation)")
    p.add_argument("--spec-file", help="file with the JSON motion spec")
    _add_trace_arg(p)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "palette":
            if args.declared_json or args.declared_file:
                result = palette_check(args.image, _load_declared(args),
                                       tolerance=args.tolerance, bits=args.bits,
                                       top_n=args.top, trace_id=args.trace_id)
            else:
                result = extract_palette(args.image, top_n=args.top,
                                         bits=args.bits, trace_id=args.trace_id)
        elif args.command == "label":
            result = label_identity(args.image_a, args.image_b, _parse_bbox(args.bbox),
                                    threshold=args.threshold,
                                    channel_tolerance=args.channel_tolerance,
                                    trace_id=args.trace_id)
        elif args.command == "text":
            result = compare_text(args.expected, args.observed,
                                  trace_id=args.trace_id)
        elif args.command == "ocr":
            result = ocr_image(args.image, lang=args.lang,
                               trace_id=args.trace_id)
            if not result["available"] or result.get("text") is None:
                result.setdefault("passed", False)
                _with_verdict(result, "ocr",
                              result.get("reason") or result.get("error")
                              or "OCR unavailable")
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 2
            if args.expected is not None:
                result = {**result, "comparison": compare_text(
                    args.expected, result["text"], trace_id=args.trace_id)}
                result["passed"] = result["comparison"]["passed"]
                result["verdict"] = result["comparison"]["verdict"]
            else:
                result["passed"] = True
                result["verdict"] = "measured_only"
        elif args.command == "dimensions":
            result = check_dimensions(args.image, expected_width=args.width,
                                      expected_height=args.height,
                                      expected_aspect=args.aspect,
                                      aspect_tolerance=args.aspect_tolerance,
                                      trace_id=args.trace_id)
        elif args.command == "drift":
            result = color_drift(args.image_a, args.image_b,
                                 threshold=args.threshold,
                                 trace_id=args.trace_id)
        elif args.command == "contact":
            result = blade_contact(
                args.image, args.colour_a, args.colour_b,
                tolerance=args.tolerance,
                contact_threshold_px=args.contact_threshold_px,
                expect_contact=args.expect == "contact",
                trace_id=args.trace_id)
        elif args.command == "penetration":
            result = penetration_proxy(
                args.image, args.attack_colour, _parse_bbox(args.torso_bbox),
                tolerance=args.tolerance,
                allowed_depth_px=args.allowed_depth_px,
                trace_id=args.trace_id)
        elif args.command == "formation":
            if bool(args.slots_json) == bool(args.grid_json):
                raise ValueError("formation needs exactly one of "
                                 "--slots-json / --grid-json")
            slots = json.loads(args.slots_json or args.grid_json)
            result = formation_proxy(
                args.image, slots,
                occupant_colour=args.occupant_colour,
                background_colour=args.background_colour,
                tolerance=args.tolerance,
                slot_radius_px=args.slot_radius_px,
                expected_count=args.expected_count,
                centroid_tolerance_px=args.centroid_tolerance_px,
                trace_id=args.trace_id)
        elif args.command == "motion":
            if bool(args.spec_json) == bool(args.spec_file):
                raise ValueError("motion needs exactly one of "
                                 "--spec-json / --spec-file")
            spec = json.loads(args.spec_json) if args.spec_json else \
                json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
            result = motion_check(args.image, spec, trace_id=args.trace_id)
        else:  # pragma: no cover - argparse enforces the set
            raise ValueError(f"unknown command: {args.command}")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = _with_verdict(
            {"error": str(exc), "passed": False, "verdict": "error"},
            "framecheck", str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2
    if "schema" not in result:  # ocr success path
        _with_verdict(result, "ocr", "OCR text recognised",
                      trace_id=getattr(args, "trace_id", None))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("verdict") == "human_review":
        return 3  # unmeasurable: human decides; not fail, not regenerate
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
