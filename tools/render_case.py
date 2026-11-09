#!/usr/bin/env python3
"""Render a CARDLE case JSON into a self-contained figure (SVG, optional PNG).

Reconstructs, for one record and one model, the front-camera triplet, the
reviewed state, the role graph, the counterfactual intervention, the model
output, and the audit verdict -- the same layout used for the paper's case
figure -- directly from a ``cardle_case_v1`` JSON produced by
``export_cases.py``.

Dependency-free: writes SVG with the standard library only.  If ``rsvg-convert``
(or ImageMagick ``convert``) is on PATH, ``--png`` also emits a PNG.

nuScenes frames are never embedded: by default the camera row shows labelled
placeholders.  ``--frames FL F FR`` references local frame paths by URL (still
no pixels written into the SVG), for a private, non-redistributed render.

Example
-------
    python tools/render_case.py --case data/cases/M_B3/<id>.json \
        --model qwen3vl_8b --output examples/case.svg --png
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# ----------------------------- palette ------------------------------------- #
INK = "#0F172A"
SLATE = "#475569"
BLUE = "#2563EB"
GREEN = "#15803D"
ROSE = "#BE123C"
AMBER = "#B45309"
PURPLE = "#6D28D9"
LIGHT = "#F1F5F9"

W = 1040
MARGIN = 24
MONO = "Consolas, 'DejaVu Sans Mono', monospace"
SANS = "'Helvetica Neue', Arial, sans-serif"


# ----------------------------- svg builder --------------------------------- #
class SVG:
    def __init__(self, width: int):
        self.w = width
        self.parts: List[str] = []

    def rect(self, x, y, w, h, fill="none", stroke=SLATE, sw=1.0, rx=6, opacity=1.0):
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'opacity="{opacity}"/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=1.4, dash=None, arrow=True):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        a = ' marker-end="url(#arrow)"' if arrow else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}{a}/>')

    def text(self, x, y, s, size=13, fill=INK, weight="normal", family=SANS,
             anchor="start", mono=False):
        fam = MONO if mono else family
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{html.escape(str(s))}</text>')

    def image(self, x, y, w, h, href):
        self.parts.append(
            f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'preserveAspectRatio="xMidYMid slice" '
            f'xlink:href="{html.escape(href)}" href="{html.escape(href)}"/>')

    def render(self, height: int) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{self.w}" height="{height}" '
            f'viewBox="0 0 {self.w} {height}" font-family="{SANS}">\n'
            f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>\n'
            f'<rect width="{self.w}" height="{height}" fill="white"/>\n')
        return head + "\n".join(self.parts) + "\n</svg>\n"


def wrap(text: str, max_chars: int) -> List[str]:
    if not text:
        return []
    words, lines, cur = str(text).split(), [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 <= max_chars:
            cur = f"{cur} {wd}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def ok_mark(svg: SVG, x, y, value: Optional[bool]):
    if value is None:
        svg.text(x, y, "n/a", size=13, fill=SLATE, weight="bold")
    elif value:
        svg.text(x, y, "✓", size=15, fill=GREEN, weight="bold")
    else:
        svg.text(x, y, "✗", size=15, fill=ROSE, weight="bold")


# ----------------------------- sections ------------------------------------ #
def section_header(svg: SVG, y: int, title: str, color=BLUE) -> int:
    svg.rect(MARGIN, y, W - 2 * MARGIN, 24, fill=color, stroke="none", rx=4)
    svg.text(MARGIN + 10, y + 17, title, size=13, fill="white", weight="bold")
    return y + 24 + 10


def render_case(case: Dict[str, Any], model: str,
                frames: Optional[List[str]]) -> str:
    svg = SVG(W)
    y = MARGIN

    # ---- title ----
    masked = " · masked" if case.get("is_masked") else ""
    svg.text(MARGIN, y + 16, "CARDLE case", size=18, fill=INK, weight="bold")
    svg.text(W - MARGIN, y + 16,
             f'{case.get("scene_name")} · {case.get("condition_id")}{masked}',
             size=12, fill=SLATE, anchor="end")
    y += 34
    svg.text(MARGIN, y, f'record: {case.get("record_id")}', size=10,
             fill=SLATE, mono=True)
    y += 16

    # ---- cameras ----
    cam_h, gap = 150, 12
    cam_w = (W - 2 * MARGIN - 2 * gap) / 3
    labels = ["FRONT-LEFT", "FRONT", "FRONT-RIGHT"]
    for i, lab in enumerate(labels):
        cx = MARGIN + i * (cam_w + gap)
        if frames and i < len(frames) and frames[i]:
            svg.image(cx, y, cam_w, cam_h, frames[i])
            svg.rect(cx, y, cam_w, cam_h, fill="none", stroke=SLATE, sw=1.0)
        else:
            svg.rect(cx, y, cam_w, cam_h, fill=LIGHT, stroke=SLATE, sw=1.0)
            svg.text(cx + cam_w / 2, y + cam_h / 2 - 4, "frame not shipped",
                     size=12, fill=SLATE, anchor="middle")
            svg.text(cx + cam_w / 2, y + cam_h / 2 + 14,
                     "(resolve via local nuScenes)", size=10, fill=SLATE,
                     anchor="middle")
        svg.text(cx + 6, y + 16, lab, size=11, fill=INK, weight="bold")
    tok = case.get("front_images", {}).get("resolve_by_sample_token", "")
    y += cam_h + 6
    svg.text(MARGIN, y + 10, f"sample token: {tok}", size=10, fill=SLATE, mono=True)
    y += 24

    # ---- reviewed state ----
    y = section_header(svg, y, "Reviewed state (semantic; masked token in grey)",
                       SLATE)
    state = case.get("semantic_state", {})
    masked_state = case.get("masked_state", {})
    var_map = {}  # semantic -> masked token, recovered from intervention/roles
    # best-effort: map via masking variable_map is not in case; show masked dict separately
    items = [(k, v) for k, v in state.items() if k != "ego_action"]
    col_w = (W - 2 * MARGIN) / 2
    row_h = 18
    rows_per_col = (len(items) + 1) // 2
    for idx, (k, v) in enumerate(items):
        col = idx // rows_per_col
        row = idx % rows_per_col
        x = MARGIN + col * col_w
        ry = y + row * row_h
        svg.text(x, ry, f"{k}", size=12, fill=INK)
        svg.text(x + col_w - 14, ry, f"{v}", size=12, fill=BLUE, weight="bold",
                 anchor="end", mono=True)
    y += rows_per_col * row_h + 6
    svg.text(MARGIN, y, f'current action: {case.get("semantic_factual_action")}'
             f'  ({case.get("factual_action")})', size=12, fill=INK, weight="bold")
    y += 22

    # ---- role graph ----
    y = section_header(svg, y, "Decision graph", BLUE)
    roles = case.get("roles", {})
    ctx = roles.get("contextual_factors", []) or []
    interv = case.get("intervention", {})
    prim_tok = interv.get("variable")
    prim_sem = interv.get("semantic_variable")
    node_w, node_h = 150, 34
    gx = MARGIN
    for tokn in ctx:
        svg.rect(gx, y, node_w, node_h, fill=LIGHT, stroke=SLATE, sw=1.0)
        svg.text(gx + node_w / 2, y + 21, str(tokn), size=12, fill=SLATE,
                 anchor="middle", mono=True)
        gx += node_w + 10
    # primary / intervened node
    py = y + node_h + 22
    svg.rect(MARGIN, py, 200, 40, fill="#DBEAFE", stroke=BLUE, sw=1.4)
    svg.text(MARGIN + 100, py + 17, f"{prim_sem}", size=12, fill=BLUE,
             weight="bold", anchor="middle")
    svg.text(MARGIN + 100, py + 32, f"primary ({prim_tok})", size=10, fill=SLATE,
             anchor="middle", mono=True)
    # gate pill
    gate = case.get("expected", {}).get("graph_gate", "?")
    gate_x = MARGIN + 250
    gate_color = GREEN if gate == "can_change" else AMBER
    svg.rect(gate_x, py, 170, 40, fill="none", stroke=gate_color, sw=1.4)
    svg.text(gate_x + 85, py + 17, "gate", size=10, fill=SLATE, anchor="middle")
    svg.text(gate_x + 85, py + 32, str(gate), size=12, fill=gate_color,
             weight="bold", anchor="middle", mono=True)
    # ego action node
    ego_x = MARGIN + 470
    svg.rect(ego_x, py, 180, 40, fill="#DCFCE7", stroke=GREEN, sw=1.4)
    svg.text(ego_x + 90, py + 17, "ego action", size=10, fill=SLATE,
             anchor="middle")
    svg.text(ego_x + 90, py + 32, str(case.get("semantic_factual_action")),
             size=12, fill=GREEN, weight="bold", anchor="middle", mono=True)
    svg.line(MARGIN + 200, py + 20, gate_x, py + 20)
    svg.line(gate_x + 170, py + 20, ego_x, py + 20)
    y = py + 40 + 16

    # ---- intervention ----
    y = section_header(svg, y, "Controlled change", PURPLE)
    coupled = interv.get("coupled_updates", {})
    coupled_s = ", ".join(f"{k} → {v}" for k, v in coupled.items()) or "none"
    svg.text(MARGIN, y,
             f'do( {prim_sem}: {interv.get("source_value")} → '
             f'{interv.get("target_value")} )', size=13, fill=PURPLE,
             weight="bold", mono=True)
    y += 18
    svg.text(MARGIN, y, f"coupled: {coupled_s}", size=12, fill=SLATE, mono=True)
    y += 18
    exp = case.get("expected", {})
    svg.text(MARGIN, y,
             f'expected: cf_action = {exp.get("semantic_cf_action")} '
             f'({exp.get("cf_action")}) · effect = {exp.get("effect")}',
             size=12, fill=INK, weight="bold")
    y += 24

    # ---- model output ----
    mo = case.get("model_outputs", {}).get(model)
    aud = case.get("audit", {}).get(model, {})
    y = section_header(svg, y, f"Model output — {model}", GREEN)
    if not mo:
        svg.text(MARGIN, y, "(no prediction for this model in this case)",
                 size=12, fill=ROSE)
        y += 20
    else:
        svg.text(MARGIN, y,
                 f'pred_cf_action = {mo.get("semantic_pred_cf_action")} '
                 f'({mo.get("pred_cf_action")})  ·  '
                 f'pred_effect = {mo.get("pred_effect")}', size=13, fill=INK,
                 weight="bold", mono=True)
        y += 18
        svg.text(MARGIN, y,
                 f'changed_factors = {mo.get("changed_factors")}  ·  '
                 f'used_graph_gate = {mo.get("used_graph_gate")}', size=11,
                 fill=SLATE, mono=True)
        y += 18
        for ln in wrap("rationale: " + (mo.get("rationale") or ""), 118):
            svg.text(MARGIN, y, ln, size=11, fill=SLATE)
            y += 15
        y += 6

    # ---- audit ----
    y = section_header(svg, y, "Audit (predicted vs expected)", INK)
    cols = [("action", aud.get("action_correct")),
            ("effect", aud.get("effect_correct")),
            ("changed factors", aud.get("factors_correct")),
            ("overall", aud.get("overall_correct"))]
    cx = MARGIN
    for label, val in cols:
        svg.text(cx, y, label, size=12, fill=SLATE)
        ok_mark(svg, cx + 120, y + 1, val)
        cx += 200
    y += 24

    return svg.render(int(y + MARGIN))


def to_png(svg_path: Path, png_path: Path) -> bool:
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-o", str(png_path), str(svg_path)],
                       check=True)
        return True
    if shutil.which("convert"):
        subprocess.run(["convert", "-density", "140", "-background", "white",
                        str(svg_path), str(png_path)], check=True)
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="Path to a cardle_case_v1 JSON.")
    ap.add_argument("--model", default=None,
                    help="Model key to display (default: first available).")
    ap.add_argument("--output", required=True, help="Output .svg path.")
    ap.add_argument("--png", action="store_true",
                    help="Also write a .png next to the SVG (needs rsvg-convert "
                         "or ImageMagick convert).")
    ap.add_argument("--frames", nargs=3, default=None,
                    metavar=("FRONT_LEFT", "FRONT", "FRONT_RIGHT"),
                    help="Optional local frame paths (referenced by URL, not "
                         "embedded; for private renders only).")
    args = ap.parse_args()

    case = json.loads(Path(args.case).read_text(encoding="utf-8"))
    models = list(case.get("model_outputs", {}).keys())
    model = args.model or (models[0] if models else None)
    if model is None:
        ap.error("case has no model_outputs and no --model given")
    if args.model and args.model not in models:
        print(f"  war: model {args.model} not in case "
              f"(available: {', '.join(models) or 'none'})", file=sys.stderr)

    svg = render_case(case, model, args.frames)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    msg = f"wrote {out}"
    if args.png:
        png = out.with_suffix(".png")
        if to_png(out, png):
            msg += f" and {png}"
        else:
            msg += " (no SVG->PNG converter found; SVG only)"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
