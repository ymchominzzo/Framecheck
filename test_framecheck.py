"""framecheck tests. Generates its own images with PIL; no fixtures needed.

Run: python3 test_framecheck.py   (prints each check, ends with ALL PASS)
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

import framecheck as fc

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def half_half(path, left, right, size=(100, 100)):
    img = Image.new("RGB", size, right)
    img.paste(Image.new("RGB", (size[0] // 2, size[1]), left), (0, 0))
    img.save(path)
    return path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # --- 1. palette extraction + deviation -----------------------------
        red_blue = half_half(tmp / "red_blue.png", (255, 0, 0), (0, 0, 255))
        pal = fc.extract_palette(red_blue, top_n=4)
        check("palette extract: 2 buckets", pal["bucket_count"] == 2,
              f"buckets={pal['bucket_count']}")
        check("palette extract: top shares 0.5/0.5",
              [c["share"] for c in pal["top_colours"]] == [0.5, 0.5],
              f"top={[(c['hex'], c['share']) for c in pal['top_colours']]}")

        ok = fc.palette_check(red_blue, [{"hex": "#FF0000", "share": 0.5},
                                         {"hex": "#0000FF", "share": 0.5}])
        check("palette check pass (declared = observed)",
              ok["passed"] and ok["verdict"] == "pass"
              and ok["total_variation_distance"] == 0.0,
              f"tvd={ok['total_variation_distance']}")

        near = fc.palette_check(red_blue, [{"hex": "#FF0000", "share": 0.6},
                                           {"hex": "#0000FF", "share": 0.4}])
        check("palette check pass within tolerance (0.6/0.4 vs 0.5/0.5)",
              near["passed"] and abs(near["total_variation_distance"] - 0.1) < 1e-9,
              f"tvd={near['total_variation_distance']} tol={near['tolerance']}")

        bad = fc.palette_check(red_blue, [{"hex": "#00FF00", "share": 1.0}])
        check("palette check fail -> regenerate_candidate (declared green)",
              not bad["passed"] and bad["verdict"] == "regenerate_candidate"
              and bad["total_variation_distance"] == 1.0,
              f"tvd={bad['total_variation_distance']}")

        # --- 2. label pixel identity ---------------------------------------
        base = Image.new("RGB", (100, 100), (30, 30, 30))
        base.paste(Image.new("RGB", (40, 20), (200, 180, 40)), (10, 10))  # label
        base_path = tmp / "label_a.png"
        base.save(base_path)

        same_label = Image.new("RGB", (100, 100), (90, 10, 120))  # bg changed
        same_label.paste(Image.new("RGB", (40, 20), (200, 180, 40)), (10, 10))
        same_path = tmp / "label_b.png"
        same_label.save(same_path)

        ident = fc.label_identity(base_path, same_path, (10, 10, 50, 30))
        check("label identity: identical label, changed background",
              ident["passed"] and ident["match_rate"] == 1.0
              and ident["region_pixels"] == 800,
              f"match_rate={ident['match_rate']}")

        altered = same_label.copy()
        altered.paste(Image.new("RGB", (20, 20), (0, 0, 0)), (10, 10))  # half label
        altered_path = tmp / "label_c.png"
        altered.save(altered_path)
        alt = fc.label_identity(base_path, altered_path, (10, 10, 50, 30))
        check("label identity: half the label altered -> fail",
              not alt["passed"] and alt["verdict"] == "label_altered"
              and alt["match_rate"] == 0.5,
              f"match_rate={alt['match_rate']}")

        try:
            fc.label_identity(base_path, same_path, (90, 90, 200, 200))
            check("label identity: out-of-bounds bbox raises", False, "no error")
        except ValueError:
            check("label identity: out-of-bounds bbox raises", True)

        # --- 3. OCR text comparison + engine availability ------------------
        m = fc.compare_text("Hello   World\n2026", "  hello world 2026 ")
        check("compare_text: whitespace/case normalised match",
              m["match"] and m["passed"] and m["diff"] == [],
              f"normalized={m['expected_normalized']!r}")

        mm = fc.compare_text("K-Prompt 2026", "K-Prompt 2025")
        check("compare_text: changed digit reported as diff",
              not mm["match"] and mm["verdict"] == "text_mismatch"
              and len(mm["diff"]) == 1
              and mm["diff"][0]["expected_text"] == "6"
              and mm["diff"][0]["observed_text"] == "5",
              f"diff={mm['diff']} similarity={mm['similarity']}")

        ocr = fc.ocr_image(base_path)
        if ocr["available"]:
            check("ocr_image: engine present, text key returned",
                  "text" in ocr, f"engine={ocr['engine']}")
        else:
            check("ocr_image: no engine -> available=false, no fabricated text",
                  ocr["available"] is False and ocr["text"] is None,
                  ocr["reason"])

        # --- 4. dimensions / aspect ----------------------------------------
        wide = tmp / "wide.png"
        Image.new("RGB", (160, 90), (10, 20, 30)).save(wide)
        dims = fc.check_dimensions(wide, expected_width=160, expected_height=90,
                                   expected_aspect="16:9")
        check("dimensions: 160x90 matches 16:9 declaration",
              dims["passed"] and dims["aspect"] == round(160 / 90, 6),
              f"aspect={dims['aspect']}")

        wrong = fc.check_dimensions(wide, expected_aspect="1:1")
        check("dimensions: 160x90 vs declared 1:1 -> fail",
              not wrong["passed"] and wrong["verdict"] == "dimension_mismatch",
              f"rel_error={wrong['checks']['aspect']['relative_error']}")

        wrong_w = fc.check_dimensions(wide, expected_width=1920)
        check("dimensions: width mismatch -> fail", not wrong_w["passed"])

        measured = fc.check_dimensions(wide)
        check("dimensions: no declaration -> measured_only",
              measured["verdict"] == "measured_only" and measured["width"] == 160)

        # --- 5. colour drift ------------------------------------------------
        black = tmp / "black.png"
        white = tmp / "white.png"
        Image.new("RGB", (50, 50), (0, 0, 0)).save(black)
        Image.new("RGB", (200, 200), (255, 255, 255)).save(white)  # diff size ok
        same = fc.color_drift(black, black)
        check("drift: identical image distance 0",
              same["passed"] and same["distance"] == 0.0)
        far = fc.color_drift(black, white)
        check("drift: black vs white -> fail",
              not far["passed"] and far["verdict"] == "colour_drift"
              and abs(far["distance"] - 441.672956) < 1e-3,
              f"distance={far['distance']}")

        grey_a = tmp / "grey_a.png"
        grey_b = tmp / "grey_b.png"
        Image.new("RGB", (50, 50), (100, 100, 100)).save(grey_a)
        Image.new("RGB", (100, 100), (103, 100, 100)).save(grey_b)  # "upscaled"
        small = fc.color_drift(grey_a, grey_b)
        check("drift: small shift within threshold -> pass",
              small["passed"] and small["distance"] == 3.0,
              f"distance={small['distance']}")

        # --- CLI: JSON output + exit codes ----------------------------------
        here = Path(__file__).parent
        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "palette", str(red_blue),
             "--declared-json",
             '[{"hex":"#FF0000","share":0.5},{"hex":"#0000FF","share":0.5}]'],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        check("CLI palette pass: JSON + exit 0",
              proc.returncode == 0 and out["passed"] is True,
              f"exit={proc.returncode}")

        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "palette", str(red_blue),
             "--declared-json", '[{"hex":"#00FF00","share":1.0}]'],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        check("CLI palette fail: JSON + exit 1",
              proc.returncode == 1 and out["verdict"] == "regenerate_candidate",
              f"exit={proc.returncode}")

        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "ocr", str(base_path)],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        if out["available"]:
            check("CLI ocr: engine present -> exit 0", proc.returncode == 0)
        else:
            check("CLI ocr: unavailable -> exit 2, available=false",
                  proc.returncode == 2 and out["available"] is False,
                  f"exit={proc.returncode}")

        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "dimensions", str(wide),
             "--aspect", "16:9"],
            capture_output=True, text=True)
        check("CLI dimensions pass: exit 0", proc.returncode == 0)

        # --- verdict/1 + canonical palette ----------------------------------
        canon = fc.palette_check(red_blue, [
            {"name": "red", "hex": "#FF0000", "share": 0.5,
             "colorspace": "srgb"},
            {"name": "blue", "hex": "#0000FF", "share": 0.5}])
        check("canonical palette + verdict/1 shape",
              canon["passed"] and canon["schema"] == "verdict/1"
              and canon["tool"] == "framecheck"
              and len(canon["lint"]) == 1 and canon["lint"][0]["ok"]
              and canon["errors"] == [] and canon["warnings"] == []
              and canon["declared_colorspaces"] == ["srgb"],
              str(canon["lint"]))
        unknown = fc.palette_check(red_blue, [
            {"name": "red", "hex": "#FF0000", "share": 0.5,
             "colorspace": "unknown"},
            {"name": "blue", "hex": "#0000FF", "share": 0.5,
             "colorspace": "unknown"}])
        check("colorspace unknown: explicit, warning, not guessed",
              unknown["passed"]
              and [w["rule"] for w in unknown["warnings"]]
              == ["palette_colorspace"]
              and unknown["declared_colorspaces"] == ["unknown"],
              str(unknown["lint"]))
        try:
            fc.palette_check(red_blue,
                             [{"name": "warm_gray", "share": 1.0}])
            name_only_rejected = False
        except ValueError as exc:
            name_only_rejected = "hex" in str(exc)
        check("name-only palette entry rejected (hex required)",
              name_only_rejected)
        for res, rule in ((ident, "label_identity"), (m, "ocr_text"),
                          (dims, "dimensions"), (same, "color_drift"),
                          (pal, "palette_extract")):
            check(f"verdict/1 merged: {rule}",
                  res["schema"] == "verdict/1"
                  and res["tool"] == "framecheck"
                  and res["lint"][0]["rule"] == rule
                  and res["lint"][0]["severity"] in
                  ("error", "warning", "note", "none"))
        check("extract palette is canonical",
              all(set(e) == {"hex", "share", "colorspace"}
                  and e["colorspace"] == "srgb" for e in pal["palette"]),
              str(pal["palette"]))


    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
