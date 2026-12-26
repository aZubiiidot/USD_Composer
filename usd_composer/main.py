"""
Application entry point for USD Composer.
"""

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QSurfaceFormat, QFont
from usd_composer.core.logging_setup import setup_logging
from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
from usd_composer.ui.main_window import ComposerMainWindow


def main():
    setup_logging()
    prefs = PreferencesManager.get_instance()
    apply_runtime_preferences(prefs)
    gl_format = QSurfaceFormat()
    gl_format.setVersion(4, 5)
    gl_format.setProfile(QSurfaceFormat.CoreProfile)
    gl_format.setDepthBufferSize(24)
    gl_format.setSamples(0)
    if os.environ.get("USD_COMPOSER_GL_DEBUG", "").strip().lower() in ("1", "true", "yes", "on"):
        gl_format.setOption(QSurfaceFormat.FormatOption.DebugContext, True)
    QSurfaceFormat.setDefaultFormat(gl_format)

    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 9))
    app.setApplicationName("USDComposer")
    app.setOrganizationName("USDComposer")

    window = ComposerMainWindow()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
