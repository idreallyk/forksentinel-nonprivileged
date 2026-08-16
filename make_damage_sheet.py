"""Contact-sheet the pallet damage catalogue against the healthy pallet.

Three columns per case, because each answers a different question:

  hero        what the damage is, from a three-quarter view
  fork RGB    what the truck faces on the insertion axis
  fork depth  what the pose head is actually handed

The healthy pallet leads the sheet so every row has something to be read
against; a lone picture of a cracked board proves nothing without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE / "runs" / "pallet_damage"
OUT = HERE.parent / "栈板损伤目录_NWPCA_7.1.png"

TILE_W = 480
LABEL_H = 44
PAD = 8
BG = (18, 18, 20)
FG = (238, 238, 238)
DIM = (150, 150, 155)
ACCENT = (120, 235, 130)
WARN = (255, 170, 90)


def load_font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def depth_preview(path: Path, width: int) -> Image.Image:
    """Colour-map the metric depth the way the head's input is scaled."""
    raw = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
    valid = raw > 0.01
    if valid.any():
        near, far = np.percentile(raw[valid], (2, 98))
    else:
        near, far = 0.0, 1.0
    scaled = np.clip((raw - near) / max(1e-6, far - near), 0.0, 1.0)
    # Turbo-ish ramp without pulling in a colormap dependency: near is warm,
    # far is cool, and no-return reads as black rather than as "touching".
    red = np.clip(1.6 - 2.2 * scaled, 0, 1)
    green = np.clip(1.4 - 2.6 * np.abs(scaled - 0.45), 0, 1)
    blue = np.clip(2.2 * scaled - 0.9, 0, 1)
    rgb = (np.dstack([red, green, blue]) * 255).astype(np.uint8)
    rgb[~valid] = 0
    image = Image.fromarray(rgb)
    return image.resize((width, int(image.height * width / image.width)))


def fit(path: Path, width: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return image.resize((width, int(image.height * width / image.width)))


def main() -> None:
    report = json.loads((SRC / "damage_report.json").read_text(encoding="utf-8"))
    cases = report["cases"]

    labels = sorted({p.name.rsplit("_", 1)[0].replace("_hero", "")
                     for p in SRC.glob("*_hero.png")})
    labels = sorted({p.name[:-len("_hero.png")] for p in SRC.glob("*_hero.png")})

    title_font = load_font(21)
    body_font = load_font(15)
    small_font = load_font(13)

    tiles = []
    for label in labels:
        hero = fit(SRC / f"{label}_hero.png", TILE_W)
        fork = fit(SRC / f"{label}_fork.png", TILE_W)
        depth = depth_preview(SRC / f"{label}_fork_depth.png", TILE_W)
        tiles.append((label, hero, fork, depth))

    row_h = max(t[1].height for t in tiles) + LABEL_H + PAD
    sheet_w = TILE_W * 3 + PAD * 4
    header_h = 96
    sheet = Image.new("RGB", (sheet_w, header_h + row_h * len(tiles) + PAD), BG)
    draw = ImageDraw.Draw(sheet)

    draw.text((PAD + 4, 16),
              "栈板损伤目录 — NWPCA Uniform Standard for Wood Pallets 2025, §7.1",
              font=title_font, fill=FG)
    draw.text((PAD + 4, 46),
              "每条按标准自身的报废阈值注入；视觉网格与叉齿碰撞体同时修改，运行期生效，不写回资产",
              font=small_font, fill=DIM)
    draw.text((PAD + 4, 68),
              "左：三视角  |  中：叉齿入位视角 RGB  |  右：同视角深度（深度头的真实输入）",
              font=small_font, fill=DIM)

    for row, (label, hero, fork, depth) in enumerate(tiles):
        y = header_h + row * row_h
        for column, image in enumerate((hero, fork, depth)):
            x = PAD + column * (TILE_W + PAD)
            sheet.paste(image, (x, y))

        case = cases.get(label)
        if case is None:
            headline = "00  完好基准 (healthy)"
            colour = ACCENT
            detail = "无注入；后续每一行都与这一行对照读"
        else:
            headline = f"{label.split('_', 1)[0]}  §{case['clause']}  {case['summary']}"
            colour = WARN if case["blocks_fork_entry"] else FG
            detail = (f"{case['threshold']}   |   删面 {case['faces_removed']} / "
                      f"{case['faces_after_subdivision']}"
                      + (f"，位移点 {case['points_twisted']}"
                         if case["points_twisted"] else "")
                      + (f"，碰撞体 {', '.join(case['colliders_changed'])}"
                         if case["colliders_changed"] else "")
                      + (f"   ← 位于叉齿扫掠体内" if case["blocks_fork_entry"] else ""))
        text_y = y + hero.height + 6
        draw.text((PAD + 4, text_y), headline, font=body_font, fill=colour)
        draw.text((PAD + 4, text_y + 20), detail, font=small_font, fill=DIM)

    sheet.save(OUT)
    print(f"{OUT}  ({sheet.width}x{sheet.height}, "
          f"{OUT.stat().st_size/1e6:.1f} MB, {len(tiles)} rows)")


if __name__ == "__main__":
    main()
