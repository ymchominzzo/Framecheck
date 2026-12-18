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


        # --- 6. colour-mask motion proxies ----------------------------------
        # Synthetic blades: red bar x10..29, blue bar x30..49 (adjacent).
        blades = Image.new("RGB", (100, 100), (0, 0, 0))
        blades.paste(Image.new("RGB", (20, 10), (255, 0, 0)), (10, 45))
        blades.paste(Image.new("RGB", (20, 10), (0, 0, 255)), (30, 45))
        blades_path = tmp / "blades.png"
        blades.save(blades_path)
        contact = fc.blade_contact(blades_path, "#FF0000", "#0000FF",
                                   trace_id="beat:b3>shot:s1>frame:f12")
        check("contact proxy: adjacent masks contact, point reported",
              contact["passed"] and contact["verdict"] == "pass"
              and contact["min_distance_px"] == 1.0
              and contact["contact_point"] == [29.5, 45.0]
              and contact["trace_id"] == "beat:b3>shot:s1>frame:f12"
              and contact["trace_schema"] == "trace/1",
              f"dist={contact['min_distance_px']} pt={contact['contact_point']}")

        apart = Image.new("RGB", (100, 100), (0, 0, 0))
        apart.paste(Image.new("RGB", (20, 10), (255, 0, 0)), (10, 45))
        apart.paste(Image.new("RGB", (20, 10), (0, 0, 255)), (60, 45))
        gap = fc.blade_contact(apart, "#FF0000", "#0000FF")
        check("contact proxy: separated masks -> no_contact_detected",
              not gap["passed"] and gap["verdict"] == "no_contact_detected"
              and gap["min_distance_px"] == 31.0,
              f"dist={gap['min_distance_px']}")
        sep_ok = fc.blade_contact(apart, "#FF0000", "#0000FF",
                                  expect_contact=False)
        check("contact proxy: expect no-contact passes when separated",
              sep_ok["passed"] and sep_ok["verdict"] == "pass")
        sep_bad = fc.blade_contact(blades, "#FF0000", "#0000FF",
                                   expect_contact=False)
        check("contact proxy: unexpected contact fails",
              not sep_bad["passed"]
              and sep_bad["verdict"] == "unexpected_contact")

        no_mask = fc.blade_contact(blades, "#00FF00", "#0000FF")
        check("contact proxy: empty mask -> human_review, not regenerate",
              no_mask["verdict"] == "human_review"
              and not no_mask["passed"] and no_mask["errors"] == []
              and "human_review_required"
              in [w["rule"] for w in no_mask["warnings"]]
              and all(w["severity"] == "warning"
                      for w in no_mask["warnings"]),
              no_mask["human_review_reason"])
        similar = fc.blade_contact(blades, "#FF0000", "#E01010")
        check("contact proxy: inseparable declared colours -> human_review",
              similar["verdict"] == "human_review",
              similar["human_review_reason"])
        huge = Image.new("RGB", (100, 100), (0, 0, 255))
        huge.paste(Image.new("RGB", (60, 100), (255, 0, 0)), (0, 0))
        huge_res = fc.blade_contact(huge, "#FF0000", "#0000FF")
        check("contact proxy: mask covering 60% -> human_review (ambiguous)",
              huge_res["verdict"] == "human_review",
              huge_res["human_review_reason"])

        # Penetration: torso bbox 50,20,90,80; red bar reaches x=69.
        thrust = Image.new("RGB", (120, 100), (0, 0, 0))
        thrust.paste(Image.new("RGB", (60, 10), (255, 0, 0)), (10, 45))
        pen = fc.penetration_proxy(thrust, "#FF0000", (50, 20, 90, 80))
        check("penetration proxy: intrusion depth measured",
              not pen["passed"]
              and pen["verdict"] == "penetration_proxy_exceeded"
              and pen["max_depth_px"] == 20 and pen["depth_ratio"] == 0.5
              and pen["inside_pixels"] == 200,
              f"depth={pen['max_depth_px']} ratio={pen['depth_ratio']} "
              f"deepest={pen['deepest_point']}")
        short = Image.new("RGB", (120, 100), (0, 0, 0))
        short.paste(Image.new("RGB", (30, 10), (255, 0, 0)), (10, 45))
        pen_ok = fc.penetration_proxy(short, "#FF0000", (50, 20, 90, 80))
        check("penetration proxy: mask stops outside bbox -> pass, depth 0",
              pen_ok["passed"] and pen_ok["max_depth_px"] == 0
              and pen_ok["deepest_point"] is None)
        pen_none = fc.penetration_proxy(short, "#00FF00", (50, 20, 90, 80))
        check("penetration proxy: absent attack colour -> human_review",
              pen_none["verdict"] == "human_review"
              and pen_none["errors"] == [])

        # Formation: 2x2 grid, green occupants.
        grid = {"origin": [20, 20], "cols": 2, "rows": 2, "dx": 40, "dy": 40}
        full = Image.new("RGB", (100, 100), (0, 0, 0))
        for sx, sy in [(20, 20), (60, 20), (20, 60), (60, 60)]:
            full.paste(Image.new("RGB", (9, 9), (0, 255, 0)), (sx - 4, sy - 4))
        form = fc.formation_proxy(full, grid, occupant_colour="#00FF00")
        check("formation proxy: all slots occupied, centroid deviation 0",
              form["passed"] and form["occupied_count"] == 4
              and form["missing_slots"] == []
              and form["centroid_deviation_px"] == 0.0,
              f"occupied={form['occupied_count']}")
        missing_one = Image.new("RGB", (100, 100), (0, 0, 0))
        for sx, sy in [(20, 20), (60, 20), (20, 60)]:
            missing_one.paste(Image.new("RGB", (9, 9), (0, 255, 0)),
                              (sx - 4, sy - 4))
        form_bad = fc.formation_proxy(missing_one, grid,
                                      occupant_colour="#00FF00")
        check("formation proxy: one slot empty -> mismatch + centroid shift",
              not form_bad["passed"]
              and form_bad["verdict"] == "formation_proxy_mismatch"
              and form_bad["occupied_count"] == 3
              and form_bad["missing_slots"] == [3]
              and abs(form_bad["centroid_deviation_px"] - 9.428138) < 1e-6,
              f"deviation={form_bad['centroid_deviation_px']}")
        form_bg = fc.formation_proxy(missing_one, [[20, 20], [60, 20],
                                                   [20, 60]],
                                     background_colour="#000000",
                                     expected_count=3)
        check("formation proxy: background-colour mode, point slots",
              form_bg["passed"] and form_bg["occupied_count"] == 3)
        form_none = fc.formation_proxy(missing_one, grid)
        check("formation proxy: no colour declared -> human_review",
              form_none["verdict"] == "human_review")
        form_empty = fc.formation_proxy(Image.new("RGB", (100, 100),
                                                  (0, 0, 0)),
                                        grid, occupant_colour="#00FF00")
        check("formation proxy: empty occupant mask -> human_review",
              form_empty["verdict"] == "human_review"
              and form_empty["errors"] == [])

        # Combined motion_check: one unmeasurable part blocks pass/fail.
        combined = fc.motion_check(
            blades_path,
            {"contact": {"colour_a": "#FF0000", "colour_b": "#0000FF"},
             "penetration": {"attack_colour": "#00FF00",
                             "torso_bbox": [50, 20, 90, 80]}},
            trace_id="beat:b1>shot:s2>frame:f3")
        check("motion_check: human_review part -> overall human_review",
              combined["verdict"] == "human_review"
              and not combined["passed"] and combined["errors"] == []
              and combined["trace_id"] == "beat:b1>shot:s2>frame:f3"
              and combined["results"]["contact"]["passed"]
              and combined["results"]["contact"]["trace_id"]
              == "beat:b1>shot:s2>frame:f3")
        combined_ok = fc.motion_check(
            blades_path,
            {"contact": {"colour_a": "#FF0000", "colour_b": "#0000FF"},
             "formation": {"slots": [[20, 50], [70, 50]],
                           "occupant_colour": "#FF0000",
                           "expected_count": 1}})
        check("motion_check: all parts pass -> pass",
              combined_ok["passed"] and combined_ok["verdict"] == "pass",
              str(combined_ok["lint"]))

        # CLI: contact pass exit 0, human_review exit 3, trace echoed.
        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "contact",
             str(blades_path), "--colour-a", "#FF0000",
             "--colour-b", "#0000FF",
             "--trace-id", "beat:b3>shot:s1>frame:f12"],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        check("CLI contact pass: JSON + exit 0 + trace_id",
              proc.returncode == 0 and out["passed"] is True
              and out["trace_id"] == "beat:b3>shot:s1>frame:f12",
              f"exit={proc.returncode}")
        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "contact",
             str(blades_path), "--colour-a", "#00FF00",
             "--colour-b", "#0000FF"],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        check("CLI contact empty mask: human_review + exit 3",
              proc.returncode == 3 and out["verdict"] == "human_review",
              f"exit={proc.returncode}")
        proc = subprocess.run(
            [sys.executable, str(here / "framecheck.py"), "motion",
             str(blades_path), "--spec-json",
             '{"contact": {"colour_a": "#FF0000", "colour_b": "#0000FF"}}'],
            capture_output=True, text=True)
        out = json.loads(proc.stdout)
        check("CLI motion combined: exit 0",
              proc.returncode == 0 and out["verdict"] == "pass",
              f"exit={proc.returncode}")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
