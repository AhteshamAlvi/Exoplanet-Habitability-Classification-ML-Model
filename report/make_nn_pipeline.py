"""Generate the ExoNet pipeline diagram used in the README.

Writes two themed SVGs (GitHub light/dark) to report/figures/:
    nn_pipeline_light.svg
    nn_pipeline_dark.svg

Run from the project root:
    python report/make_nn_pipeline.py

Edit the layout below (all coordinates are in SVG pixels) and re-run.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).parent / "figures"
W, H = 1460, 625
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# Class colours match utils/constants.py COLORS
CLASS = {"nonhab": "#2196F3", "meso": "#FF9800", "psychro": "#4CAF50"}

THEMES = {
    "light": dict(bg="#ffffff", panel="#f6f8fa", panel_stroke="#d0d7de",
                  box="#ffffff", box_stroke="#8c959f", text="#1f2328",
                  muted="#59636e", accent="#0969da", accent_fill="#ddf4ff",
                  data_fill="#fff8c5", data_stroke="#d4a72c", arrow="#57606a"),
    "dark":  dict(bg="#0d1117", panel="#161b22", panel_stroke="#30363d",
                  box="#0d1117", box_stroke="#6e7681", text="#e6edf3",
                  muted="#9198a1", accent="#4493f8", accent_fill="#0c2d6b",
                  data_fill="#2e2a16", data_stroke="#9e7a1a", arrow="#9198a1"),
}


def build(t):
    out = []
    add = out.append

    def panel(x, y, w, h, title, align="start"):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" '
            f'fill="{t["panel"]}" stroke="{t["panel_stroke"]}"/>')
        tx = x + 14 if align == "start" else x + w - 14
        add(f'<text x="{tx}" y="{y + 22}" text-anchor="{align}" font-size="13.5" '
            f'font-weight="600" fill="{t["muted"]}">{escape(title)}</text>')

    def box(x, y, w, h, lines, kind="plain", stroke=None):
        fill, stk = {
            "plain":  (t["box"], t["box_stroke"]),
            "accent": (t["accent_fill"], t["accent"]),
            "data":   (t["data_fill"], t["data_stroke"]),
        }[kind]
        stk = stroke or stk
        sw = 2 if stroke else 1.2
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" '
            f'fill="{fill}" stroke="{stk}" stroke-width="{sw}"/>')
        text_block(x + w / 2, y + h / 2, lines)

    def text_block(cx, cy, lines, lh=16):
        top = cy - (len(lines) * lh) / 2 + 12
        for i, line in enumerate(lines):
            weight = ' font-weight="600"' if i == 0 else ""
            size = 13 if i == 0 else 12
            colour = t["text"] if i == 0 else t["muted"]
            add(f'<text x="{cx}" y="{top + i * lh}" text-anchor="middle" '
                f'font-size="{size}"{weight} fill="{colour}">{escape(line)}</text>')

    def arrow(points, dashed=False, colour=None):
        c = colour or t["arrow"]
        d = "M" + " L".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        marker = "arr-accent" if colour == t["accent"] else "arr"
        add(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.6"{dash} '
            f'marker-end="url(#{marker})"/>')

    def label(x, y, s, anchor="middle", italic=False):
        style = ' font-style="italic"' if italic else ""
        add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="11.5"{style} '
            f'fill="{t["muted"]}">{escape(s)}</text>')

    # ── Header ────────────────────────────────────────────────────────────────
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    add("<defs>")
    for mid, col in (("arr", t["arrow"]), ("arr-accent", t["accent"])):
        add(f'<marker id="{mid}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" '
            f'orient="auto" markerUnits="userSpaceOnUse">'
            f'<path d="M0,0 L9,4.5 L0,9 z" fill="{col}"/></marker>')
    add("</defs>")
    add(f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>')

    # ── Panels ────────────────────────────────────────────────────────────────
    panel(20, 30, 210, 290, "1 · Data")
    panel(250, 30, 820, 290, "2 · ExoNet forward pass  (1,348 parameters)")
    panel(1090, 30, 350, 290, "3 · Two heads → hierarchical probabilities")
    panel(20, 345, 1420, 260, "4 · Training loop (starts at the loss, reads right → left)", align="end")

    # ── 1 · Data ──────────────────────────────────────────────────────────────
    box(35, 65, 180, 56, ["Balanced train", "698 rows · SMOTE + Tomek"], "data")
    box(35, 150, 85, 56, ["Val", "140 rows"], "data")
    box(130, 150, 85, 56, ["Train", "558 rows"], "data")
    box(60, 235, 155, 66, ["Held-out test", "1,114 rows", "1,100 / 6 / 8"], "data")
    arrow([(100, 121), (100, 135), (77, 135), (77, 150)])
    arrow([(150, 121), (150, 135), (172, 135), (172, 150)])
    label(40, 228, "stratified 80/20 carve", anchor="start", italic=True)
    # Train → Input
    arrow([(215, 178), (240, 178), (240, 140), (270, 140)])

    # ── 2 · ExoNet forward pass ───────────────────────────────────────────────
    cy = 140
    box(270, 100, 90, 80, ["Input x", "(B, 17)", "17 scaled", "features"])
    box(390, 100, 160, 80, ["Feature embedding", "own weight + bias", "per feature, then GELU",
                            "→ (B, 17, 8)"], "accent")
    box(580, 95, 210, 90, ["Cross-feature attention", "LayerNorm → 2-head MHA → +res",
                           "LayerNorm → FFN 8→16→8 → +res", "→ (B, 17, 8)"], "accent")
    box(820, 100, 100, 80, ["Mean-pool", "over 17", "tokens", "→ (B, 8)"])
    box(950, 100, 100, 80, ["Concat", "[pooled, x]", "→ (B, 25)", "dropout 0.3"])
    arrow([(360, cy), (390, cy)])
    arrow([(550, cy), (580, cy)])
    arrow([(790, cy), (820, cy)])
    arrow([(920, cy), (950, cy)])
    # Skip connection
    arrow([(315, 180), (315, 235), (1000, 235), (1000, 180)], dashed=True)
    label(657, 255, "skip connection: raw features bypass the attention block", italic=True)
    label(657, 290, "B = batch size  ·  17 features become 17 tokens of width 8", italic=True)

    # ── 3 · Heads + probabilities ─────────────────────────────────────────────
    box(1105, 70, 130, 80, ["Habitability head", "habitable vs not", "Linear 25 → 1", "→ z_hab"], "accent")
    box(1105, 185, 130, 90, ["Subtype head", "cons. vs optim.", "25→16 · GELU · 16→2",
                             "→ z_sub"], "accent")
    arrow([(1050, cy), (1075, cy), (1075, 110), (1105, 110)])
    arrow([(1075, cy), (1075, 230), (1105, 230)])

    box(1290, 70, 140, 54, ["P(non-habitable)", "1 − σ(z_hab)"], stroke=CLASS["nonhab"])
    box(1290, 140, 140, 54, ["P(conservative)", "σ(z_hab) · s[0]"], stroke=CLASS["meso"])
    box(1290, 210, 140, 54, ["P(optimistic)", "σ(z_hab) · s[1]"], stroke=CLASS["psychro"])
    # habitability head feeds all three
    arrow([(1235, 110), (1290, 97)])
    arrow([(1235, 110), (1290, 160)])
    arrow([(1235, 110), (1290, 222)])
    # subtype head feeds conservative + optimistic
    arrow([(1235, 230), (1290, 182)], colour=t["accent"])
    arrow([(1235, 230), (1290, 248)], colour=t["accent"])
    label(1105, 300, "s = softmax(z_sub)", anchor="start", italic=True)

    # ── 4 · Training loop (reads right → left) ────────────────────────────────
    ly = 440
    box(1190, 400, 235, 80, ["Hierarchical loss", "class-weighted NLL(log P, y)",
                             "+ 0.5 · BCE(z_hab, y > 0)"], "accent")
    box(985, 400, 170, 80, ["AdamW step", "lr 3e-4 · wd 1e-4", "batch 32"])
    box(745, 400, 205, 80, ["Validate on 140 rows", "val MCC →", "ReduceLROnPlateau",
                            "(×0.5, patience 8)"])
    # Early-stop diamond
    dx, dy, hw, hh = 600, ly, 100, 58
    add(f'<polygon points="{dx},{dy - hh} {dx + hw},{dy} {dx},{dy + hh} {dx - hw},{dy}" '
        f'fill="{t["box"]}" stroke="{t["box_stroke"]}" stroke-width="1.2"/>')
    text_block(dx, dy, ["Stop?", "25 epochs with", "no val-MCC gain"])
    box(330, 405, 140, 70, ["Restore best", "val-MCC weights"])
    box(40, 395, 250, 90, ["Evaluate on held-out test", "argmax log P → MCC, F1 macro",
                           "seed 42 run:", "MCC 0.614 · F1 macro 0.697"], "data")

    # Probabilities → loss
    arrow([(1360, 264), (1360, 400)])
    label(1368, 335, "log P", anchor="start", italic=True)
    arrow([(1190, ly), (1155, ly)])
    arrow([(985, ly), (950, ly)])
    arrow([(745, ly), (dx + hw, ly)])
    arrow([(dx - hw, ly), (470, ly)])
    label(485, ly - 8, "yes", anchor="middle")
    arrow([(330, ly), (290, ly)])
    # No → next epoch loop
    arrow([(dx, dy + hh), (dx, 560), (1307, 560), (1307, 480)])
    label(950, 578, "no → next epoch (max 300)", italic=True)
    # Test rows → evaluate
    arrow([(137, 301), (137, 395)])
    label(145, 350, "test rows", anchor="start", italic=True)

    add("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        path = OUT_DIR / f"nn_pipeline_{name}.svg"
        path.write_text(build(theme), encoding="utf-8")
        print(f"wrote {path}")
