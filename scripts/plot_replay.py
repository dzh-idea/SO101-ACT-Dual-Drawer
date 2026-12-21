"""Render a synthetic dry-run trace. Requires Pillow, no graphics server or network."""

import argparse
import json
import math
from pathlib import Path


def read_trace(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not 2 <= len(rows) <= 300:
        raise ValueError("Plot a single 2–300 frame simulation")
    for i, row in enumerate(rows):
        if (
            row.get("source") != "mock"
            or row["episode"] != rows[0]["episode"]
            or row["frame"] != i
            or (i and row["image_ns"] <= rows[i - 1]["image_ns"])
        ):
            raise ValueError("Expected a contiguous simulated episode")
        lo, hi = row["bounds"][2]
        if not lo - 1e-7 <= row["guarded_target"][2] <= hi + 1e-7:
            raise ValueError("Target outside logged bounds")
    return rows


def render(rows, frame=None):
    from PIL import Image, ImageDraw, ImageFont

    ink, grey, teal, copper = "#162F49", "#53687D", "#00796E", "#A84717"
    mint, white = "#C4E6E0", "#FFFFFF"
    image = Image.new("RGB", (2048, 944), white)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=16, color=ink, anchor="la", bold=False):
        font = ImageFont.load_default(size=size * 2)
        draw.text((x * 2, y * 2), text, fill=color, anchor=anchor, font=font, stroke_width=int(bold))

    def line(points, color, width=1):
        draw.line(
            [(round(x * 2), round(y * 2)) for x, y in points], fill=color, width=width * 2, joint="curve"
        )

    t = [(r["image_ns"] - rows[0]["image_ns"]) / 1e6 for r in rows]
    raw = [r["prediction"][2] for r in rows]
    guarded = [r["guarded_target"][2] for r in rows]
    low, high = zip(*(r["bounds"][2] for r in rows), strict=True)
    prior = [rows[0]["state"][2]] + guarded[:-1]
    step = max(abs(y - x) for x, y in zip(prior, guarded, strict=True))
    bottom = math.floor((min(*low, *raw) - 1) / 5) * 5
    top = math.ceil((max(*high, *raw) + 1) / 5) * 5
    stride = max(5, 5 * math.ceil((top - bottom) / 35))

    def x(millis):
        return 78 + 890 * millis / t[-1]

    def y(value):
        return 394 - 242 * (value - bottom) / (top - bottom)

    def points(seq):
        return [(x(a), y(b)) for a, b in zip(t, seq, strict=True)]

    label(
        34,
        18,
        f"SIMULATION    /    SO-101    /    HELD-OUT EPISODE {rows[0]['episode']}",
        14,
        teal,
        bold=True,
    )
    label(34, 45, "From ACT prediction to elbow command", 27, bold=True)
    label(977, 23, "Largest command step", 15, grey, "ra")
    label(977, 46, f"{step:.2f} deg", 26, teal, "ra", True)
    line([(34, 92), (986, 92)], "#DEE6EB")
    label(35, 108, "Elbow angle (deg)", 16, grey)
    for pos, name, color in [
        (364, "ACT prediction", copper),
        (561, "Allowed range", mint),
        (760, "Simulated command", teal),
    ]:
        line([(pos, 119), (pos + 25, 119)], color, 12 if color == mint else 4)
        label(pos + 35, 108, name, 16, ink)
    for tick in range(bottom, top + 1, stride):
        line([(78, y(tick)), (968, y(tick))], "#A4B9CB" if tick == 0 else "#E2E9EF")
        label(62, y(tick), f"{tick}", 15, grey, "rm")
    band = points(low) + points(high)[::-1]
    draw.polygon([(2 * a, 2 * b) for a, b in band], fill=mint)
    for seq, color in [(raw, copper), (guarded, teal)]:
        line(points(seq), color, 3)
        for px, py in points(seq):
            draw.ellipse((2 * px - 5, 2 * py - 5, 2 * px + 5, 2 * py + 5), fill=color)
    for i in range(6):
        v = t[-1] * i / 5
        label(x(v), 407, f"{v:.0f}", 15, grey, "ma")
    label(523, 436, "Recorded time (ms)", 16, grey, "ma")
    if frame is not None:
        at = x(t[frame])
        line([(at, 149), (at, 396)], ink)
        for series, color in [(raw, copper), (guarded, teal)]:
            px, py = 2 * at, 2 * y(series[frame])
            draw.ellipse((px - 12, py - 12, px + 12, py + 12), fill=color, outline=white, width=4)
    return image.resize((1024, 472), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path, help="New directory for a PNG and optional animation")
    parser.add_argument("--gif", action="store_true")
    args = parser.parse_args()
    rows = read_trace(args.trace)
    args.output.mkdir(parents=True, exist_ok=False)
    render(rows).save(args.output / "replay.png")
    if args.gif:
        # Limit the number of full-size rasters held at once for longer recordings.
        indices = sorted(
            {round(i * (len(rows) - 1) / min(29, len(rows) - 1)) for i in range(min(30, len(rows)))}
        )
        images = [render(rows, i).quantize(colors=128) for i in indices]
        images[0].save(
            args.output / "replay.gif", save_all=True, append_images=images[1:], duration=140, loop=0
        )


if __name__ == "__main__":
    main()
