"""Start the application."""
import logging
import sys
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QStandardPaths, Qt
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMessageBox


def create_application(argv):
    """OpenGL options must be set before the QApplication exists."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(argv)
    app.setApplicationName("Triptych360")
    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_application(sys.argv)
    from .controller import MainWindow
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    old_settings = Path(__file__).resolve().parent.parent / "config.json"
    try:
        window = MainWindow(folder / "config.json", old_settings)
    except RuntimeError as e:
        QMessageBox.critical(None, "Triptych360", str(e))
        return 1
    window.show()
    return app.exec()
