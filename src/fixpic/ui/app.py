"""נקודת כניסה לממשק: `python -m fixpic.app [קובץ תמונה]`. QApplication ב-RTL, חלון ראשי, פתיחת קובץ מהשורה."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ..diagnostics import install_crash_handlers, setup_logging
from ..strings import t
from .crash_dialog import CrashNotifier
from .engine import default_engine_factory
from .icon import app_icon, set_windows_app_id
from .main_window import MainWindow
from .theme import apply_theme


def create_app(argv: list[str] | None = None, *, theme: bool = True) -> QApplication:
    """QApplication קיים או חדש, עם כיוון RTL ושם האפליקציה (עברית בלבד, PARITY-SPEC §2), וערכת העיצוב (`theme.py`:
    Fusion, בהיר/כהה לפי Windows)."""
    set_windows_app_id()
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setLayoutDirection(Qt.RightToLeft)
    app.setApplicationName(t("app.name"))
    app.setWindowIcon(app_icon())           # אייקון לכל החלונות והדיאלוגים, וסרגל המשימות
    if theme:
        apply_theme(app)
    return app


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    setup_logging()                         # M5: יומן מקומי מתגלגל; כשל ביצירתו אינו מפיל את היישום
    app = create_app(argv)
    notifier = CrashNotifier()
    install_crash_handlers(on_crash=notifier.notify)
    win = MainWindow(engine_factory=default_engine_factory())
    notifier.parent_widget = win
    win.show()
    if len(argv) > 1:
        win.open_path(argv[1])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
