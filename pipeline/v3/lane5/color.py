"""Frozen RE-002 finishing recipe and low-frequency golden-hour variants."""
import cv2
import numpy as np
from .common import CFG, image, png


def daylight(src_path, registered, reference, dest):
    src, gen = image(src_path), image(registered)
    ref = cv2.resize(cv2.imread(str(reference)), src.shape[1::-1], interpolation=cv2.INTER_AREA)
    lab, target = [cv2.cvtColor(a, cv2.COLOR_BGR2LAB) for a in (src, gen)]
    for c in range(3):
        low = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), CFG['base_sigma'])
        lab[..., c] = np.clip(low(target[..., c]) + (lab[..., c] - low(lab[..., c])) * (1 if c == 0 else .5), 0, 255)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(gen, cv2.COLOR_BGR2HSV)
    sky = (np.arange(len(src))[:, None] < int(len(src)*.48)) & (hsv[...,0] > 78) & (hsv[...,0] < 135) & (hsv[...,1] > 20)
    alpha = cv2.GaussianBlur(sky.astype(np.float32), (0,0), 9)
    w = CFG['base_color_push']
    for c in range(3):
        ch = ((1-alpha)*out[...,c] + alpha*gen[...,c]).astype(np.uint8).astype(np.float32)
        matched = (ch-ch.mean()) * np.clip((ref[...,c].std()+1e-5)/(ch.std()+1e-5), .7, 1.3) + ref[...,c].mean()
        out[...,c] = np.clip(ch*(1-w)+matched*w, 0, 255)
    png(dest, out)


def grade(src, strength):
    # A broad horizontal light field, added to native pixels; never resample the detail.
    field = np.linspace(.45, 1., src.shape[1], dtype=np.float32)[None,:] * strength
    warm = src.copy()
    for c, weight in enumerate((-.7, .25, 1.)):
        warm[...,c] = np.clip(src[...,c] + np.rint(weight*field), 0, 255)
    before, after = [cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[...,1] for a in (src,warm)]
    # Avoid forcing a hue shift onto cool colors at the cost of their saturation.
    np.copyto(warm, src, where=(after < before)[...,None])
    return warm
