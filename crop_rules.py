"""Core crop and confidence rules from ENSET06, extracted without study data or paths."""
import math
import numpy as np

FIX, BAND, AD, NEW = ARMS = ('fixed_x2', 'fixed_x2_band', 'adaptive', 'adaptive_band')
ROI_MARGIN_MULT_FIXED = 3

class Stop(Exception):
    pass

def require(ok, msg):
    if not ok:
        raise Stop(msg)

def multiplier(s):
    require(math.isfinite(s) and 0<=s<=1,'score_invalide')
    return 2 if s>.7 else 3 if s>.4 else 5

def controls(arm,s):
    k=multiplier(s)
    require(arm in ARMS,'bras_invalide')
    return (k if arm in (AD,NEW) else 2),tuple(float(arm in (BAND,NEW) and k==m) for m in (2,3,5))

def get_fixed_roi(img_f, coords, mult=ROI_MARGIN_MULT_FIXED):
    """Marge fixe (utilisé par dual_v1)."""
    H, W = img_f.shape
    x1, y1, x2, y2 = coords
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    m = int(max(x2 - x1, y2 - y1) * mult)
    roi = img_f[max(0, cy - m):min(H, cy + m), max(0, cx - m):min(W, cx + m)]
    return roi if (roi.shape[0] >= 20 and roi.shape[1] >= 20) else img_f
