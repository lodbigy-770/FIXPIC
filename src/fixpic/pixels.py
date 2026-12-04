"""אינדוקס בוליאני מהיר לתמונות RGB uint8 ([H,W,3]).

`img[sel]` ו-`img[sel] = vals` של numpy על מערך תלת-ערוצי עובדים ערוץ-ערוץ, ואיטיים פי כ-10 מאותה פעולה על מערך
דו-ממדי. כאן כל פיקסל (3 בתים) נקרא כאיבר אחד (`void3`), כך שהתוצאה זהה לבייט ל-`img[sel]` / `img[sel] = vals`
(נמדד: 12MP, כ-0.4 שנייה -> כ-0.04). מערך שהפיקסלים בו אינם רציפים (צעד שונה מ-3 בתים) עובר לאינדוקס הרגיל.
"""
from __future__ import annotations

import numpy as np

_PX = np.dtype((np.void, 3))


def _px_view(a: np.ndarray) -> np.ndarray | None:
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or a.strides[2] != 1 or a.strides[1] != 3:
        return None
    return a.view(_PX)[..., 0]


def gather_rgb(img: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """כמו `img[sel]` (sel: bool [H,W]): מערך חדש ורציף [N,3] uint8."""
    v = _px_view(img)
    if v is None:
        return img[sel]
    return v[sel].view(np.uint8).reshape(-1, 3)


def scatter_rgb(img: np.ndarray, sel: np.ndarray, vals: np.ndarray) -> None:
    """כמו `img[sel] = vals` (vals: [N,3] uint8, N = מספר ה-True ב-sel), במקום."""
    v = _px_view(img)
    if v is None or vals.dtype != np.uint8 or vals.ndim != 2 or vals.shape[1] != 3:
        img[sel] = vals
        return
    v[sel] = np.ascontiguousarray(vals).view(_PX)[:, 0]
