"""Uniformly scale an articulated MJCF asset, joint-limit-consistent.

Scales every length quantity by k; leaves angular quantities alone:
  - <mesh scale="...">          x k   (geometry)
  - <body pos="...">            x k   (kinematic-tree offsets)
  - <joint type="slide" range>  x k   (prismatic limits are lengths)
  - <joint type="hinge"> range  UNCHANGED (angular limits are scale-invariant)
  - <joint pos="...">           x k   (anchor offsets are lengths)

Usage: python tools/oracle/scale_articulated_asset.py <mobility.xml> <k> [out.xml]
Writes in place when out.xml is omitted. Idempotent only in the sense that
running twice scales twice - keep the original in git.
"""

import re
import sys


def _scale_vec(val: str, k: float) -> str:
    return " ".join(f"{float(v) * k:.6g}" for v in val.split())


def scale_mjcf(text: str, k: float) -> str:
    def scale_attr(m: re.Match) -> str:
        return f'{m.group(1)}"{_scale_vec(m.group(2), k)}"'

    # mesh scale
    text = re.sub(r'(<mesh\b[^>]*?\bscale=)"([^"]+)"', scale_attr, text)
    # body pos
    text = re.sub(r'(<body\b[^>]*?\bpos=)"([^"]+)"', scale_attr, text)

    # joints: slide range + any joint pos; hinge range untouched
    def scale_joint(m: re.Match) -> str:
        tag = m.group(0)
        tag = re.sub(r'(\bpos=)"([^"]+)"', scale_attr, tag)
        if 'type="slide"' in tag:
            tag = re.sub(r'(\brange=)"([^"]+)"', scale_attr, tag)
        return tag

    text = re.sub(r"<joint\b[^>]*>", scale_joint, text)
    return text


def main() -> None:
    src, k = sys.argv[1], float(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else src
    with open(src) as f:
        text = f.read()
    with open(out, "w") as f:
        f.write(scale_mjcf(text, k))
    print(f"scaled {src} by {k} -> {out}")


if __name__ == "__main__":
    demo = '<body pos="1 2 3"><joint type="slide" range="-0.01 0.01" pos="0 0 0"/>' \
           '<joint name="h" range="-0.5 1.4"/><mesh scale="0.5 0.5 0.5"/></body>'
    got = scale_mjcf(demo, 0.8)
    assert 'pos="0.8 1.6 2.4"' in got
    assert 'range="-0.008 0.008"' in got
    assert 'range="-0.5 1.4"' in got, got  # hinge angular limits untouched
    assert 'scale="0.4 0.4 0.4"' in got
    if len(sys.argv) > 1:
        main()
    else:
        print("self-check OK")
