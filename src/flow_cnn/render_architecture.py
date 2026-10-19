"""Render the historical baseline diagram from two supplied grayscale images.

This is a fixed schematic, not automatic model introspection. The attention
inset describes the proposal at the time of the original baseline experiment.
"""

import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image


def render(first_image, second_image, output):
    """Embed a preprocessed 0.1-second image pair in a standalone SVG."""
    # Build the SVG as text so it can include the input images without extra files.
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1700" height="780" viewBox="0 0 1700 780">
    <title>Two-frame velocity CNN: tested baseline and proposed attention extension</title>
    <desc>Recorded 64 by 64 grayscale frames feed four convolution and ReLU layers, global average pooling, flattening and a signed two-component linear velocity output. Attention is a separately marked untested proposal.</desc>
    <defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#425466"/></marker><marker id="amberArrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#ad6412"/></marker></defs>
    <rect width="1700" height="780" fill="white"/>
    <style>text{font-family:DejaVu Sans,sans-serif;fill:#1c3044} .small{font-size:18px}.body{font-size:21px}.label{font-size:23px;font-weight:600}.muted{fill:#546577}.line{fill:none;stroke:#425466;stroke-width:2.4;marker-end:url(#arrow)}</style>"""
    ]

    def text(x, y, value, cls="body", anchor="middle"):
        # Escape labels before adding them to SVG markup.
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{html.escape(value)}</text>'
        )

    def line(x1, y1, x2, y2):
        # Draw a connector between stages in the network diagram.
        svg.append(f'<path class="line" d="M{x1},{y1} L{x2},{y2}"/>')

    def block(x, side, depth, front, top, edge):
        # Draw one feature-map block with a front face and two visible sides.
        y = 320 - side / 2
        svg.append(
            f'<path d="M{x},{y} l{depth},-{depth * 0.55} h{side} l-{depth},{depth * 0.55} Z" fill="{top}" stroke="{edge}"/>'
        )
        svg.append(
            f'<path d="M{x + side},{y} l{depth},-{depth * 0.55} v{side} l-{depth},{depth * 0.55} Z" fill="{edge}" stroke="{edge}"/>'
        )
        svg.append(
            f'<rect x="{x}" y="{y}" width="{side}" height="{side}" fill="{front}" stroke="{edge}" stroke-width="1.6"/>'
        )
        for i in range(1, 4):
            offset = depth * i / 4
            svg.append(
                f'<path d="M{x + side + offset},{y - offset * 0.55} v{side}" fill="none" stroke="white" stroke-opacity=".35"/>'
            )
        return x + side + depth

    text(55, 58, "Two-frame velocity CNN", "label", "start")
    text(
        55,
        91,
        "Tested simulation baseline · 49,882 trainable parameters · forward / right velocity",
        "body",
        "start",
    )
    svg.append('<rect x="55" y="120" width="1590" height="3" fill="#dce6ed"/>')

    # Check each supplied frame and embed it directly in the finished SVG.
    for path, y, label in [
        (first_image, 174, "Frame t − 0.1 s"),
        (second_image, 340, "Frame t"),
    ]:
        with Image.open(path) as source:
            if source.size != (64, 64) or source.mode != "L":
                raise ValueError(
                    "Expected a 64x64 grayscale image; preprocess before rendering"
                )
            im = source.copy()
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode()
        svg.append(
            f'<image x="70" y="{y}" width="128" height="128" image-rendering="pixelated" xlink:href="data:image/png;base64,{encoded}"/>'
        )
        svg.append(
            f'<rect x="70" y="{y}" width="128" height="128" fill="none" stroke="#425466"/>'
        )
        text(134, y - 13, label, "small")
        svg.append(
            f'<path d="M210,{y + 64} H238 V320" fill="none" stroke="#425466" stroke-width="2"/>'
        )
    line(238, 320, 316, 320)
    text(134, 503, "2 × 64 × 64", "label")
    text(134, 535, "Shared normalization", "small")
    text(134, 559, "over both frames", "small")

    # These dimensions describe the fixed baseline diagram, not a loaded checkpoint.
    stages = [
        (330, 180, 18, "24 × 64 × 64", "5 × 5 · s = 1 · p = 2"),
        (600, 125, 28, "32 × 32 × 32", "3 × 3 · s = 2 · p = 1"),
        (820, 88, 39, "48 × 16 × 16", "3 × 3 · s = 2 · p = 1"),
        (1010, 62, 50, "64 × 8 × 8", "3 × 3 · s = 2 · p = 1"),
    ]
    ends = []
    for i, (x, size, depth, shape, kernel) in enumerate(stages):
        end = block(x, size, depth, "#b9ddeb", "#dceff5", "#558ba2")
        ends.append(end)
        center = x + (size + depth) / 2
        text(center, 184, f"Conv {i + 1}", "label")
        text(center, 211, "+ ReLU", "small")
        text(center, 503, shape, "body")
        text(center, 535, kernel.split(" · ")[0] + " kernel", "small")
        text(center, 559, " · ".join(kernel.split(" · ")[1:]), "small")
        if i:
            line(ends[i - 1] + 12, 320, x - 14, 320)
    line(ends[-1] + 12, 320, 1180, 320)
    block(1195, 34, 16, "#bce0cf", "#e0f2e8", "#598d77")
    text(1220, 249, "Global average", "small")
    text(1220, 273, "pooling", "small")
    text(1220, 503, "64 × 1 × 1", "body")
    line(1258, 320, 1312, 320)
    svg.append(
        '<rect x="1326" y="279" width="17" height="82" fill="#bce0cf" stroke="#598d77"/>'
    )
    text(1335, 251, "Flatten", "small")
    text(1335, 503, "64", "body")
    line(1356, 320, 1430, 320)
    svg.append(
        '<rect x="1445" y="279" width="155" height="82" rx="8" fill="#e8eef5" stroke="#667e99" stroke-width="1.6"/>'
    )
    text(1522, 312, "v forward", "body")
    text(1522, 342, "v right", "body")
    text(1522, 251, "Linear 64 → 2", "label")
    text(1522, 503, "2 values · m/s", "body")
    text(1522, 535, "Signed output · no ReLU", "small")

    svg.append(
        '<path d="M1157,330 V581 H933 V607" fill="none" stroke="#ad6412" stroke-width="2" stroke-dasharray="7 5" marker-end="url(#amberArrow)"/>'
    )
    svg.append(
        '<rect x="560" y="612" width="1050" height="100" rx="10" fill="#fff7eb" stroke="#ad6412" stroke-width="1.6" stroke-dasharray="7 5"/>'
    )
    text(585, 643, "PROPOSED EXTENSION · before pooling", "label", "start")
    text(
        585,
        671,
        "8 × 8 locations → 64 tokens, each with 64 features → self-attention → same feature shape",
        "small",
        "start",
    )
    text(
        585,
        696,
        "Not in the tested checkpoint; head count and robustness benefits still to be evaluated.",
        "small",
        "start",
    )
    text(55, 637, "Spatial sizes shrink;", "small", "start")
    text(55, 663, "feature channels increase.", "small", "start")
    text(
        55,
        743,
        "Shapes: channels × height × width; batch dimension omitted. s: stride; p: zero padding. Blocks are schematic, not activation maps.",
        "small",
        "start",
    )
    svg.append("</svg>")
    Path(output).write_text("\n".join(svg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_image")
    parser.add_argument("second_image")
    parser.add_argument("output", help="Destination SVG path")
    args = parser.parse_args()
    render(args.first_image, args.second_image, args.output)
