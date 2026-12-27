import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pause(milliseconds):
    """Run the app for a while.

    Do not use QTest.qWait here. It keeps Python's lock while Qt runs, and Qt's
    audio thread needs that lock to shut down, so the two can freeze each other.
    QEventLoop.exec releases the lock, as app.exec does in the real app.
    """
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


@pytest.fixture(scope="session")
def app():
    from triptych.app import create_application
    return create_application(["tests"])


@pytest.fixture
def wait(app):
    def until(condition, timeout=10.0):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end, "timed out"
            pause(10)
        pause(60)
    return until


@pytest.fixture
def make_window(app, tmp_path, monkeypatch):
    from triptych import controller
    monkeypatch.setattr(controller, "IDLE_SECONDS", 1e9)
    windows = []

    def make(name="config.json"):
        window = controller.MainWindow(tmp_path / name)
        window.show()
        windows.append(window)
        return window
    yield make
    for window in windows:
        window.close()


@pytest.fixture
def window(make_window):
    return make_window()
