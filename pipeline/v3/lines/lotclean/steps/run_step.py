"""Runs one step the way the prototype did: from its build folder, with the input folder in RE_IN. A picture that can't be read stops it."""
import os
from pathlib import Path
import runpy
import sys

import cv2

HERE = Path(__file__).resolve().parent
read = cv2.imread


def imread(path, *flags):
    pixels = read(path, *flags)
    if pixels is None:
        raise FileNotFoundError(path)
    return pixels


if __name__ == '__main__':
    step, os.environ['RE_IN'] = sys.argv[1:3]
    sys.path[0] = str(HERE)
    sys.argv = [step]
    cv2.imread = imread
    runpy.run_path(str(HERE / step), run_name='__main__')
