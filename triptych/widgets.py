"""Small custom controls."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QSlider, QStyle, QStyleOptionSlider


class SeekSlider(QSlider):
    """A slider that jumps to wherever you click."""

    def __init__(self):
        super().__init__(Qt.Horizontal)

    def _value_at(self, x):
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        handle = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self).width()
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), round(x - handle / 2), max(1, self.width() - handle))

    def _go(self, event):
        value = self._value_at(event.position().x())
        self.setSliderPosition(value)
        self.sliderMoved.emit(value)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self._go(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._go(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self._go(event)
            self.setSliderDown(False)


class DragPad(QLabel):
    """Drag to look around, scroll to zoom."""
    dragged = Signal(float, float)
    scrolled = Signal(float)

    def __init__(self):
        super().__init__("Drag here to look around\nScroll to zoom")
        self.setObjectName("DragPad")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(110)
        self.setCursor(Qt.OpenHandCursor)
        self._last = None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._last = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._last is not None:
            delta = event.position() - self._last
            self._last = event.position()
            self.dragged.emit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event):
        self._last = None
        self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, event):
        self.scrolled.emit(event.angleDelta().y())
        event.accept()


class MonitorBadge(QLabel):
    """A large label shown briefly on a monitor, to identify it."""

    def __init__(self, text, screen):
        super().__init__(text, None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #007AFF; color: white; font-size: 48px; font-weight: 600; padding: 40px;")
        self.adjustSize()
        self.move(screen.geometry().center() - self.rect().center())
