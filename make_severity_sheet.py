"""Contact-sheet the graded damage catalogue: one clause per row, four severities.

Reading a single damage across its ladder is the point here -- what changes
between "still serviceable" and "component all but separated" -- so severity
runs across the columns and the clause down the rows.  The healthy pallet leads
each sheet as column zero, because a crack means nothing without the board it
used to be.

Two sheets come out:

  overview   every clause at every severity, three-quarter view only
  fork       the same grid from the fork-entry viewpoint, in depth, which is
             what the pose head is actually handed
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE / "runs" / "pallet_damage_graded"
HEALTHY = HERE / "runs" / "pallet_damage"

TILE_W = 340
LABEL_H = 40
ROW_LABEL_H = 34
PAD = 6
BG = (18, 18, 20)
FG = (238, 238, 238)
DIM = (150, 150, 155)
LEVEL_COLOUR = {
    1: (150, 200, 150),
    2: (235, 210, 120),
    3: (245, 160, 90),
    4: (245, 105, 105),
}


def load_font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def depth_preview(path: Path, width: int) -> Image.Image:
    raw = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
    valid = raw > 0.01
    near, far = (np.percentile(raw[valid], (2, 98)) if valid.any() else (0.0, 1.0))
    scaled = np.clip((raw - near) / max(1e-6, far - near), 0.0, 1.0)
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


def load_reports() -> dict:
    merged = {}
    for path in sorted(SRC.glob("damage_report*.json")):
        merged.update(json.loads(path.read_text(encoding="utf-8"))["cases"])
    return merged


def build(view: str, out_path: Path, title: str) -> None:
    reports = load_reports()
    by_clause: dict[str, dict[int, tuple[str, dict]]] = {}
    for label, case in reports.items():
        level = case["level"]
        clause_key = label.split("_", 1)[1].rsplit("_L", 1)[0]
        by_clause.setdefault(clause_key, {})[level] = (label, case)

    clauses = sorted(by_clause, key=lambda k: (
        [int(part) for part in k.split("_")[0].split(".")], k))

    title_font = load_font(20)
    row_font = load_font(15)
    cell_font = load_font(12)
    head_font = load_font(14)

    def tile_for(label: str) -> Image.Image:
        if view == "depth":
            return depth_preview(SRC / f"{label}_fork_depth.png", TILE_W)
        return fit(SRC / f"{label}_{view}.png", TILE_W)

    probe = tile_for(next(iter(reports)))
    tile_h = probe.height
    row_h = tile_h + LABEL_H + ROW_LABEL_H + PAD
    columns = 5  # healthy + four levels
    sheet_w = PAD + columns * (TILE_W + PAD)
    header_h = 104
    sheet = Image.new("RGB", (sheet_w, header_h + row_h * len(clauses) + PAD), BG)
    draw = ImageDraw.Draw(sheet)

    draw.text((PAD + 4, 14), title, font=title_font, fill=FG)
    draw.text((PAD + 4, 42),
              "严重度阶梯取自标准 Table 3(裂纹按占构件长度 1/4 · 1/3 · 1/2 · 3/4 · 近乎断开),"
              "§7.1 的报废线落在 L2",
              font=cell_font, fill=DIM)
    heads = ["完好基准", "L1 minor 尚可用", "L2 threshold 报废线",
             "L3 severe 3/4 构件", "L4 critical 近乎断开"]
    for column, text in enumerate(heads):
        colour = FG if column == 0 else LEVEL_COLOUR[column]
        draw.text((PAD + column * (TILE_W + PAD) + 4, 76), text,
                  font=head_font, fill=colour)

    healthy_src = (HEALTHY / ("00_healthy_fork_depth.png" if view == "depth"
                              else f"00_healthy_{view}.png"))

    for row, clause_key in enumerate(clauses):
        y = header_h + row * row_h
        levels = by_clause[clause_key]
        sample = levels[min(levels)][1]
        draw.text((PAD + 4, y), f"§{sample['clause']}  {clause_key}",
                  font=row_font, fill=FG)

        tile_y = y + ROW_LABEL_H
        if healthy_src.exists():
            healthy = (depth_preview(healthy_src, TILE_W) if view == "depth"
                       else fit(healthy_src, TILE_W))
            sheet.paste(healthy, (PAD, tile_y))
            draw.text((PAD + 4, tile_y + tile_h + 4), "无损伤",
                      font=cell_font, fill=DIM)

        for level in sorted(levels):
            label, case = levels[level]
            x = PAD + level * (TILE_W + PAD)
            sheet.paste(tile_for(label), (x, tile_y))
            colour = LEVEL_COLOUR[level]
            draw.text((x + 4, tile_y + tile_h + 4), case["summary"][:58],
                      font=cell_font, fill=colour)
            detail = f"删面 {case['faces_removed']}"
            if case["points_twisted"]:
                detail += f" · 位移点 {case['points_twisted']}"
            if case["colliders_changed"]:
                detail += f" · 碰撞体 {', '.join(case['colliders_changed'])}"
            if case["blocks_fork_entry"]:
                detail += "  ← 叉齿扫掠体内"
            draw.text((x + 4, tile_y + tile_h + 20), detail[:64],
                      font=cell_font, fill=DIM)

    sheet.save(out_path)
    print(f"{out_path.name}  {sheet.width}x{sheet.height}  "
          f"{out_path.stat().st_size/1e6:.1f} MB  {len(clauses)} clauses")


def main() -> None:
    build("hero", HERE.parent / "栈板损伤分级_三视角.png",
          "栈板损伤分级 — NWPCA §7.1 × 四档严重度(三视角)")
    build("depth", HERE.parent / "栈板损伤分级_叉齿视角深度.png",
          "栈板损伤分级 — 叉齿入位视角深度(深度头的真实输入)")


if __name__ == "__main__":
    main()
