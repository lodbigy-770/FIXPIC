"""Feathering פנימי: alpha ∈ [0,1] שאינו חורג מהמסכה (מחוץ למסכה alpha = 0, כלומר זהות לבייט).
alpha עולה לינארית עם המרחק מקצה המסכה עד `feather` פיקסלים. רכיב דק (קו, שריטה) מנורמל לעובי שלו,
כדי שמרכזו יוחלף במלואו ולא ישאר "רפאים" של האובייקט."""
from __future__ import annotations

import cv2
import numpy as np


def feather_alpha(mask: np.ndarray, feather: int) -> np.ndarray:
    """mask uint8 0/1 -> float32 alpha באותו גודל. feather <= 0: alpha = mask."""
    if feather <= 0:
        return mask.astype(np.float32)
    # alpha = clip(dist / f, 0, 1), כש-f של רכיב = min(feather, max(מרחק מרבי ברכיב, 1)); מחוץ למסכה 0.
    # פיקסל במרחק >= feather שייך לרכיב שה-f שלו הוא feather, ולכן ה-alpha שלו בדיוק 1. החישוב לכל רכיב (מקסימום
    # ו-f) נדרש רק על הפיקסלים שמתחת ל-feather (טבעת דקה בקצה של אזור גדול, או משיכות דקות), ולא על כל המסכה.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    fe = np.float32(feather)
    thick = dist >= fe
    out = thick.astype(np.float32)
    thin = dist > 0
    thin &= ~thick
    if not thin.any():
        return out
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    maxd = np.zeros(n, np.float32)
    maxd[labels[thick]] = fe
    lt, dt = labels[thin], dist[thin]
    np.maximum.at(maxd, lt, dt)
    f = np.minimum(fe, np.maximum(maxd, np.float32(1.0)))
    out[thin] = np.clip(dt / f[lt], 0.0, 1.0)
    return out
