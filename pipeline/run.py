#!/usr/bin/env python3
"""Finish a generated daytime image against an original property photo.

Lighting generation is deliberately supplied externally through --lighting-image;
this CLI performs the reproducible registered detail transfer and look grade.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from finish_v2 import finish

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--lighting-image",required=True,type=Path,help="Codex-generated daylight rendition aligned to input")
    p.add_argument("--reference",type=Path,default=Path("input/fraser/berj_edit.jpg"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--grade-strength",type=float,default=.35)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    finish(a.input,a.lighting_image,a.reference,a.out/"finished.jpg",a.grade_strength)
    print(a.out/"finished.jpg")
if __name__=="__main__": main()
