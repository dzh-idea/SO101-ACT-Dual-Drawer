"""Render the synthetic elbow comparison using only the Python standard library."""

import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET


def plot(folder: Path):
    with (folder / "elbow.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 960 360",
        width="960",
        height="360",
        role="img",
    )
    ET.SubElement(
        svg, "title"
    ).text = "Synthetic elbow tracking at 30 Hz for two measured-position limits"
    ET.SubElement(svg, "rect", width="960", height="360", fill="#f8fafc")

    def label(x, y, s, sz=14, bold=False, anchor="start"):
        attr = {
            "font-size": str(sz),
            "font-weight": "600" if bold else "400",
            "text-anchor": anchor,
            "font-family": "Arial, sans-serif",
            "fill": "#193049",
        }
        ET.SubElement(svg, "text", x=str(x), y=str(y), **attr).text = s

    def line(x1, y1, x2, y2, color="#d1dbe5", w=1):
        ET.SubElement(svg, "path", d=f"M{x1} {y1} L{x2} {y2}", stroke=color, **{"stroke-width": str(w)})

    label(32, 36, "Elbow tracking", 23, True)
    label(32, 60, "Synthetic response at 30 Hz", 15)
    label(64, 86, "Elbow angle (deg)", 14, True)
    for val in range(-12, 37, 12):
        y = 250 - val * 4
        line(64, y, 928, y)
        label(51, y + 5, str(val), anchor="end")
    for n in range(5):
        x = 64 + n * 216
        line(x, 300, x, 306, "#637889")
        label(x, 326, str(n), anchor="middle")
    label(495, 347, "Time (s)", anchor="middle")
    for cap, key, title, color, x in [
        ("3", "request_deg", "Request", "#65758a", 450),
        ("3", "sim_state_deg", "3° limit", "#c05411", 615),
        ("15", "sim_state_deg", "15° limit", "#036d86", 770),
    ]:
        seq = [r for r in rows if r["relative_deg"] == cap]
        points = " ".join(f"{64 + int(r['frame']) * 7.2:.1f},{250 - 4 * float(r[key]):.2f}" for r in seq)
        style = {"stroke-width": "3", "stroke-linejoin": "round"}
        if key == "request_deg":
            style["stroke-dasharray"] = "6 5"
        ET.SubElement(svg, "polyline", points=points, stroke=color, fill="none", **style)
        if key == "request_deg":
            for start in (x, x + 11, x + 22):
                line(start, 46, start + 6, 46, color, 3)
        else:
            line(x, 46, x + 30, 46, color, 3)
        label(x + 40, 51, title, 16, True)
    with (folder / "response.svg").open("xb") as f:
        ET.ElementTree(svg).write(f, encoding="utf-8")
        f.write(b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
