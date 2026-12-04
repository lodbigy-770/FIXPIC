"""אייקוני קו לסרגל הכלים, מצוירים בקוד (בלי קבצי תמונה): חדים בכל קנה מידה של מסך ובצבע הטקסט של הפלטה.

`icon(name, widget)` מחזיר QIcon עם מצב רגיל, מושבת ו"מסומן" (טקסט על צבע ההדגשה). הציור על רשת 24x24; כל האייקונים
מצוירים בקו בעובי 1.8. ב-RTL אייקוני Undo/Redo מוחלפים במראה (החץ של "ביטול" מצביע לכיוון הקריאה).
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from .theme import colors_for

_SIZES = (16, 20, 24, 32, 48)


def _arrow_head(p: QPainter, tip: QPointF, dx: float, dy: float) -> None:
    p.drawLine(tip, QPointF(tip.x() + dx, tip.y() - dy))
    p.drawLine(tip, QPointF(tip.x() + dx, tip.y() + dy))


def _open(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(3, 19)
    path.lineTo(3, 6)
    path.quadTo(3, 5, 4, 5)
    path.lineTo(9, 5)
    path.lineTo(11, 7)
    path.lineTo(19, 7)
    path.quadTo(20, 7, 20, 8)
    path.lineTo(20, 10)
    p.drawPath(path)
    body = QPainterPath()
    body.moveTo(3, 19)
    body.lineTo(6, 11)
    body.lineTo(22, 11)
    body.lineTo(19, 19)
    body.closeSubpath()
    p.drawPath(body)


def _save(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(5, 4)
    path.lineTo(16, 4)
    path.lineTo(20, 8)
    path.lineTo(20, 19)
    path.quadTo(20, 20, 19, 20)
    path.lineTo(5, 20)
    path.quadTo(4, 20, 4, 19)
    path.lineTo(4, 5)
    path.quadTo(4, 4, 5, 4)
    p.drawPath(path)
    p.drawRect(QRectF(8, 4, 7, 5))
    p.drawRect(QRectF(7.5, 13, 9, 7))


def _paste(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(5, 5, 14, 16), 2, 2)
    p.drawRoundedRect(QRectF(9, 3, 6, 4), 1.5, 1.5)
    p.drawLine(QPointF(9, 12), QPointF(15, 12))
    p.drawLine(QPointF(9, 16), QPointF(13, 16))


def _undo(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(6, 9)
    path.lineTo(15, 9)
    path.cubicTo(18.5, 9, 20, 11.5, 20, 14)
    path.cubicTo(20, 16.5, 18.5, 19, 15, 19)
    path.lineTo(10, 19)
    p.drawPath(path)
    _arrow_head(p, QPointF(6, 9), 3.5, 3.5)


def _redo(p: QPainter) -> None:
    p.save()
    p.translate(24, 0)
    p.scale(-1, 1)
    _undo(p)
    p.restore()


def _reset(p: QPainter) -> None:
    p.drawArc(QRectF(4.5, 4.5, 15, 15), 100 * 16, 290 * 16)
    tip = QPointF(10.5, 4.8)
    p.drawLine(tip, QPointF(13.5, 2.3))
    p.drawLine(tip, QPointF(13.6, 7.4))


def _fit(p: QPainter) -> None:
    for (x, y, sx, sy) in ((4, 4, 1, 1), (20, 4, -1, 1), (4, 20, 1, -1), (20, 20, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + 5 * sx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 5 * sy))
    p.drawRoundedRect(QRectF(8, 8.5, 8, 7), 1, 1)


def _actual(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(3, 5, 18, 14), 2.5, 2.5)
    p.drawLine(QPointF(8, 9), QPointF(8, 15))
    p.drawLine(QPointF(16, 9), QPointF(16, 15))
    p.drawLine(QPointF(6.8, 10), QPointF(8, 9))
    p.drawLine(QPointF(14.8, 10), QPointF(16, 9))
    p.drawPoint(QPointF(12, 10.5))
    p.drawPoint(QPointF(12, 13.5))


def _zoom(p: QPainter, plus: bool) -> None:
    p.drawEllipse(QRectF(4, 4, 12, 12))
    p.drawLine(QPointF(14.5, 14.5), QPointF(20, 20))
    p.drawLine(QPointF(7, 10), QPointF(13, 10))
    if plus:
        p.drawLine(QPointF(10, 7), QPointF(10, 13))


def _cancel(p: QPainter) -> None:
    p.drawEllipse(QRectF(4, 4, 16, 16))
    p.drawLine(QPointF(9, 9), QPointF(15, 15))
    p.drawLine(QPointF(15, 9), QPointF(9, 15))


def _compare(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(3, 5, 18, 14), 2, 2)
    p.drawLine(QPointF(12, 3), QPointF(12, 21))
    path = QPainterPath()
    path.moveTo(5, 17)
    path.lineTo(8.5, 12.5)
    path.lineTo(11, 15)
    p.drawPath(path)


def _eye(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(2.5, 12)
    path.cubicTo(6, 6, 18, 6, 21.5, 12)
    path.cubicTo(18, 18, 6, 18, 2.5, 12)
    p.drawPath(path)
    p.drawEllipse(QPointF(12, 12), 3, 3)


_PAINTERS: dict[str, Callable[[QPainter], None]] = {
    "open": _open, "save": _save, "paste": _paste, "undo": _undo, "redo": _redo, "reset": _reset, "fit": _fit,
    "actual": _actual, "zoom_in": lambda p: _zoom(p, True), "zoom_out": lambda p: _zoom(p, False),
    "cancel": _cancel, "compare": _compare, "eye": _eye,
}


def _pixmap(name: str, size: int, color: QColor, mirror: bool) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.scale(size / 24, size / 24)
    if mirror:
        p.translate(24, 0)
        p.scale(-1, 1)
    p.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    _PAINTERS[name](p)
    p.end()
    return pm


def icon(name: str, widget: QWidget | None = None) -> QIcon:
    """אייקון בשם `name` (ראו `_PAINTERS`) בצבעי הפלטה של `widget` (או של היישום)."""
    c = colors_for(widget)
    rtl = widget is not None and widget.layoutDirection() == Qt.RightToLeft
    mirror = rtl and name in ("undo", "redo")
    ic = QIcon()
    for s in _SIZES:
        ic.addPixmap(_pixmap(name, s, QColor(c.text), mirror), QIcon.Normal, QIcon.Off)
        ic.addPixmap(_pixmap(name, s, QColor(c.disabled), mirror), QIcon.Disabled, QIcon.Off)
        ic.addPixmap(_pixmap(name, s, QColor(c.accent_text), mirror), QIcon.Normal, QIcon.On)
        ic.addPixmap(_pixmap(name, s, QColor(c.accent_text), mirror), QIcon.Active, QIcon.On)
    return ic
