"""ערכת עיצוב אחידה (סגנון Fusion + פלטה + QSS אחד) עם מצב בהיר/כהה לפי Windows.

חוזים:
- `apply_theme(app)` קובע סגנון Fusion, פלטה בהירה או כהה לפי `QStyleHints.colorScheme()` (ההגדרה של Windows), וגיליון
  סגנונות אחד (`stylesheet`). שינוי מצב המערכת בזמן ריצה מוחל מחדש אוטומטית (`colorSchemeChanged`).
- כל הצבעים מוגדרים כאן בלבד (`Colors`); הקנבס לוקח מכאן את צבע משטח העבודה (`workspace_color`) ואת צבעי מצב "אין
  תמונה" (`drop_colors`), לפי בהירות הפלטה של הווידג'ט (כך שגם בלי `apply_theme`, למשל בבדיקות, הכל עקבי).
- כפתור "ראשי" (פעולה עיקרית בלוח) מסומן במאפיין `primary=true` ומקבל את צבע ההדגשה; תוויות בשורת המצב מסומנות
  במאפיין `pill=true`.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget


@dataclass(frozen=True)
class Colors:
    window: str
    base: str
    alt_base: str
    surface: str          # כותרות לוחות, סרגל כלים, שורת מצב
    text: str
    muted: str
    border: str
    hover: str
    pressed: str
    accent: str
    accent_hover: str
    accent_text: str
    workspace: str        # רקע הקנבס מסביב לתמונה
    disabled: str


LIGHT = Colors(window="#f3f4f6", base="#ffffff", alt_base="#f7f8fa", surface="#fbfbfc", text="#1f2328",
               muted="#5f6670", border="#d5d8de", hover="#e8ebf0", pressed="#dde2ea", accent="#2563eb",
               accent_hover="#1d4ed8", accent_text="#ffffff", workspace="#e3e6eb", disabled="#a3a8b0")
DARK = Colors(window="#202227", base="#17191d", alt_base="#1c1e22", surface="#25282e", text="#e6e8eb",
              muted="#9aa1ab", border="#3a3e46", hover="#30343b", pressed="#3a3f48", accent="#4c8dff",
              accent_hover="#6aa1ff", accent_text="#ffffff", workspace="#141518", disabled="#5e646d")


def is_dark_palette(pal: QPalette) -> bool:
    return pal.color(QPalette.Window).lightness() < 128


def colors_for(widget: QWidget | None = None) -> Colors:
    pal = widget.palette() if widget is not None else QGuiApplication.palette()
    return DARK if is_dark_palette(pal) else LIGHT


def workspace_color(widget: QWidget) -> QColor:
    """רקע משטח העבודה של הקנבס: ניטרלי ומעט כהה/בהיר מהחלון, כדי שהתמונה תבלוט."""
    return QColor(colors_for(widget).workspace)


def drop_colors(widget: QWidget) -> tuple[QColor, QColor, QColor]:
    """(מסגרת, טקסט משני, הדגשה) לאזור הגרירה של קנבס ריק."""
    c = colors_for(widget)
    return QColor(c.border), QColor(c.muted), QColor(c.accent)


def system_is_dark() -> bool:
    app = QGuiApplication.instance()
    if app is None:
        return False
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:                      # Qt ישן מ-6.5: אין מידע, בהיר
        return False


def palette_for(c: Colors) -> QPalette:
    p = QPalette()
    roles = {
        QPalette.Window: c.window, QPalette.WindowText: c.text, QPalette.Base: c.base,
        QPalette.AlternateBase: c.alt_base, QPalette.ToolTipBase: c.surface, QPalette.ToolTipText: c.text,
        QPalette.PlaceholderText: c.muted, QPalette.Text: c.text, QPalette.Button: c.surface,
        QPalette.ButtonText: c.text, QPalette.BrightText: "#ff5555", QPalette.Highlight: c.accent,
        QPalette.HighlightedText: c.accent_text, QPalette.Link: c.accent, QPalette.Light: c.base,
        QPalette.Midlight: c.hover, QPalette.Mid: c.border, QPalette.Dark: c.border, QPalette.Shadow: "#000000",
    }
    for role, col in roles.items():
        p.setColor(role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(c.disabled))
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor(c.border))
    return p


def stylesheet(c: Colors) -> str:
    return f"""
QToolTip {{ color: {c.text}; background: {c.surface}; border: 1px solid {c.border}; border-radius: 6px; padding: 5px 8px; }}

QMenuBar {{ background: {c.surface}; border-bottom: 1px solid {c.border}; padding: 1px 6px; }}
QMenuBar::item {{ padding: 3px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {c.hover}; }}
QMenuBar::item:pressed {{ background: {c.pressed}; }}
QMenu {{ background: {c.base}; border: 1px solid {c.border}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 14px 6px 28px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c.hover}; color: {c.text}; }}
QMenu::item:disabled {{ color: {c.disabled}; }}
QMenu::separator {{ height: 1px; background: {c.border}; margin: 5px 8px; }}

QToolBar {{ background: {c.surface}; border: none; border-bottom: 1px solid {c.border}; padding: 1px 8px; spacing: 4px; }}
QToolBar::separator {{ background: {c.border}; width: 1px; margin: 6px 6px; }}
QToolButton {{ border: 1px solid transparent; border-radius: 7px; padding: 2px 6px; background: transparent; }}
QToolButton:hover {{ background: {c.hover}; border-color: {c.border}; }}
QToolButton:pressed {{ background: {c.pressed}; }}
QToolButton:checked {{ background: {c.accent}; color: {c.accent_text}; border-color: {c.accent}; }}
QToolButton:checked:hover {{ background: {c.accent_hover}; }}
QToolButton:disabled {{ color: {c.disabled}; }}

QDockWidget {{ font-weight: 600; }}
QDockWidget::title {{ background: {c.surface}; padding: 3px 10px; border-bottom: 1px solid {c.border};
                      border-top: 1px solid {c.border}; text-align: right; }}
QMainWindow::separator {{ background: {c.border}; width: 1px; height: 1px; }}
QScrollArea {{ background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QPushButton {{ background: {c.base}; border: 1px solid {c.border}; border-radius: 7px; padding: 6px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {c.hover}; }}
QPushButton:pressed {{ background: {c.pressed}; }}
QPushButton:disabled {{ color: {c.disabled}; background: {c.alt_base}; border-color: {c.border}; }}
QPushButton:default {{ border-color: {c.accent}; }}
QPushButton[primary="true"] {{ background: {c.accent}; color: {c.accent_text}; border-color: {c.accent}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {c.accent_hover}; border-color: {c.accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {c.alt_base}; color: {c.disabled}; border-color: {c.border}; font-weight: 400; }}

QLineEdit, QComboBox {{ background: {c.base}; border: 1px solid {c.border}; border-radius: 6px; padding: 3px 6px; min-height: 20px; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {c.accent}; }}
QLineEdit:disabled {{ color: {c.disabled}; background: {c.alt_base}; }}

QSlider::groove:horizontal {{ height: 4px; background: {c.border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {c.accent}; border-radius: 2px; }}
QSlider::add-page:horizontal {{ background: {c.border}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c.base}; border: 2px solid {c.accent}; width: 12px; height: 12px;
                               margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ background: {c.hover}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {c.border}; border-color: {c.border}; }}

QCheckBox, QRadioButton {{ spacing: 8px; padding: 3px 0; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c.disabled}; }}

QLabel[hint="true"] {{ color: {c.muted}; background: {c.alt_base}; border: 1px solid {c.border}; border-radius: 8px; padding: 8px; }}
QLabel[section="true"] {{ color: {c.muted}; font-weight: 600; padding-top: 4px; }}

QStatusBar {{ background: {c.surface}; border-top: 1px solid {c.border}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ padding: 0 4px; }}
QLabel[pill="true"] {{ background: {c.alt_base}; border: 1px solid {c.border}; border-radius: 9px; padding: 1px 9px; color: {c.muted}; }}
QLabel[pill="accent"] {{ background: {c.accent}; border: 1px solid {c.accent}; border-radius: 9px; padding: 1px 9px; color: {c.accent_text}; }}
QProgressBar {{ background: {c.border}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {c.accent}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c.border}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {c.muted}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}

QTableWidget, QTableView, QPlainTextEdit, QTextEdit {{ background: {c.base}; border: 1px solid {c.border}; border-radius: 6px; }}
QHeaderView::section {{ background: {c.surface}; border: none; border-bottom: 1px solid {c.border}; padding: 5px 8px; }}
"""


def apply_theme(app: QApplication, dark: bool | None = None) -> bool:
    """מחיל Fusion + פלטה + QSS. `dark=None` = לפי Windows (ומעקב אחרי שינוי בזמן ריצה). מחזיר האם הוחל מצב כהה."""
    if dark is None:
        dark = system_is_dark()
        hints = app.styleHints()
        if not getattr(app, "_fixpic_theme_hooked", False) and hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(lambda _s: apply_theme(app))
            app._fixpic_theme_hooked = True
    c = DARK if dark else LIGHT
    app.setStyle("Fusion")
    app.setPalette(palette_for(c))
    app.setStyleSheet(stylesheet(c))
    return dark
