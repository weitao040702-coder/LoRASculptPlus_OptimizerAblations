"""Write the training diagram in Figure 1 as a standalone SVG."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def diagram_stages(config):
    """Return the three adapter stages using the configured pruning threshold."""
    return [
        ("Initialization", "Set all direction", "scales to zero."),
        (f"After {config['warmup_steps']} steps", "Select and fix each", "LLM generator mask."),
        ("Inference export", "Save effective factors", "as an ordinary adapter."),
    ]


def main():
    """Rebuild the publication-size figure from the final method configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="destination SVG file")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config = json.loads((repo / "configs/orbit_stiefel.json").read_text(encoding="utf-8"))
    width = 160 * 72 / 25.4  # A4 text width with 25 mm margins, in points.
    height, gap = 55, 14
    box_width = (width - 2 * gap) / 3
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     width=f"{width:.3f}pt", height=f"{height}pt",
                     viewBox=f"0 0 {width:.3f} {height}", role="img")
    ET.SubElement(svg, "title").text = "OrbitStiefel training and inference export"
    for index, stage in enumerate(diagram_stages(config)):
        x = index * (box_width + gap)
        ET.SubElement(svg, "rect", x=f"{x:.3f}", y="0", width=f"{box_width:.3f}",
                      height=str(height), fill="#f4f6f7", stroke="#a7b1b7",
                      attrib={"stroke-width": "0.45"})
        for line_index, (line, y) in enumerate(zip(stage, (14, 31, 45))):
            ET.SubElement(svg, "text", x=f"{x + box_width / 2:.3f}", y=str(y), attrib={
                "text-anchor": "middle", "font-family": "Times New Roman, Times, serif",
                "font-size": "12", "font-weight": "bold" if line_index == 0 else "normal",
                "fill": "#17202a",
            }).text = line
        if index < 2:
            left = x + box_width + 1
            ET.SubElement(svg, "path", d=f"M {left:.3f} 27.5 h 11 m -3 -2 l 3 2 -3 2",
                          stroke="#17202a", fill="none", attrib={"stroke-width": "0.45"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(args.output, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
