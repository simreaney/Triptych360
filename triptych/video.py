"""Video with sound. Qt decodes on its own threads (using the graphics hardware
where it can), keeps picture and sound together, and drops late frames."""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoFrameFormat, QVideoSink

log = logging.getLogger(__name__)
PF = QVideoFrameFormat.PixelFormat


@dataclass(frozen=True)
class Colour:
    layout: int = 0  # matches layout_mode in the shader
    swap_uv: bool = False
    full_range: bool = False
    bt601: bool = False
    scale: float = 1.0


@dataclass
class Frame:
    planes: list
    colour: Colour


# pixel format -> (layout, bytes per sample, chroma width divisor, chroma height divisor)
_YUV = {
    PF.Format_NV12: (1, 1, 2, 2),
    PF.Format_NV21: (1, 1, 2, 2),
    PF.Format_P010: (1, 2, 2, 2),
    PF.Format_P016: (1, 2, 2, 2),
    PF.Format_YUV420P: (2, 1, 2, 2),
    PF.Format_YV12: (2, 1, 2, 2),
    PF.Format_YUV422P: (2, 1, 2, 1),
    PF.Format_YUV420P10: (2, 2, 2, 2),
}


def _plane(video_frame, index, width, height, channels, sample_bytes):
    stride = video_frame.bytesPerLine(index)
    row = width * channels * sample_bytes
    data = np.frombuffer(video_frame.bits(index), np.uint8)
    if len(data) < stride * (height - 1) + row:
        raise ValueError("The video frame is incomplete.")
    data = np.lib.stride_tricks.as_strided(data, (height, row), (stride, 1), writeable=False)
    if sample_bytes == 2:
        data = np.ascontiguousarray(data).view("<u2")
    return data.reshape(height, width, channels) if channels > 1 else data


def read_frame(video_frame, use):
    """Call use(Frame) while the frame's memory is available."""
    fmt = video_frame.surfaceFormat()
    pixel_format = fmt.pixelFormat()
    if pixel_format not in _YUV or not video_frame.map(QVideoFrame.MapMode.ReadOnly):
        image = video_frame.toImage().convertToFormat(QImage.Format.Format_RGB888)
        if image.isNull():
            raise ValueError("This video format is not supported.")
        data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        use(Frame([data[:, :image.width() * 3].reshape(image.height(), image.width(), 3)], Colour()))
        return
    try:
        layout, size, div_x, div_y = _YUV[pixel_format]
        w, h = video_frame.width(), video_frame.height()
        cw, ch = (w + div_x - 1) // div_x, (h + div_y - 1) // div_y
        planes = [_plane(video_frame, 0, w, h, 1, size)]
        if layout == 1:
            planes.append(_plane(video_frame, 1, cw, ch, 2, size))
        else:
            planes += [_plane(video_frame, i, cw, ch, 1, size) for i in (1, 2)]
        space = fmt.colorSpace()
        spaces = QVideoFrameFormat.ColorSpace
        use(Frame(planes, Colour(
            layout=layout,
            swap_uv=pixel_format in (PF.Format_NV21, PF.Format_YV12),
            full_range=fmt.colorRange() == QVideoFrameFormat.ColorRange.ColorRange_Full,
            bt601=space == spaces.ColorSpace_BT601 or (space == spaces.ColorSpace_Undefined and h < 720),
            scale=65535 / 1023 if pixel_format == PF.Format_YUV420P10 else 1.0,
        )))
    finally:
        video_frame.unmap()


class VideoPlayer(QObject):
    first_frame = Signal(str)
    position_changed = Signal(int, int)  # position and length, in milliseconds
    playing_changed = Signal(bool)
    ended = Signal()
    failed = Signal(str, str)            # path, message

    def __init__(self, show_frame, parent=None):
        super().__init__(parent)
        self._show_frame = show_frame
        self._path = None
        self._waiting = False
        self._draw_queued = False
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._on_frame)
        self._audio = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setVideoOutput(self._sink)
        self._player.setAudioOutput(self._audio)
        self._player.positionChanged.connect(lambda p: self.position_changed.emit(p, self._player.duration()))
        self._player.durationChanged.connect(lambda d: self.position_changed.emit(self._player.position(), d))
        self._player.playbackStateChanged.connect(lambda s: self.playing_changed.emit(self.playing))
        self._player.mediaStatusChanged.connect(self._on_status)
        self._player.errorOccurred.connect(lambda code, text: self._fail(text))

    @property
    def active(self):
        return self._path is not None

    @property
    def playing(self):
        return self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def open(self, path, loop=True):
        self.stop()
        self._path, self._waiting = str(path), True
        self._player.setLoops(QMediaPlayer.Loops.Infinite if loop else 1)
        self._player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
        self._player.play()

    def stop(self):
        self._path, self._waiting = None, False
        self._player.stop()
        self._player.setSource(QUrl())

    def toggle(self):
        if self.active:
            self._player.pause() if self.playing else self._player.play()

    def seek(self, milliseconds):
        if self.active:
            self._player.setPosition(int(milliseconds))

    def set_volume(self, percent, muted):
        self._audio.setVolume((percent / 100) ** 2)  # closer to how loudness is heard
        self._audio.setMuted(muted)

    def _on_frame(self, _frame):
        # If drawing falls behind, several of these arrive together: draw once.
        if self.active and not self._draw_queued:
            self._draw_queued = True
            QTimer.singleShot(0, self._draw)

    def _draw(self):
        self._draw_queued = False
        frame = self._sink.videoFrame()
        if not self.active or not frame.isValid():
            return
        try:
            read_frame(frame, self._show_frame)
        except Exception as e:
            log.exception("Could not show a video frame")
            self._fail(str(e))
            return
        if self._waiting:
            self._waiting = False
            self.first_frame.emit(self._path)

    def _on_status(self, status):
        if not self.active:
            return
        if status == QMediaPlayer.MediaStatus.LoadedMedia and not self._player.hasVideo():
            self._fail("The file has no video in it.")
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            # Wait for Qt's player to finish what it is doing before changing file.
            QTimer.singleShot(0, lambda path=self._path: self._path == path and self.ended.emit())

    def _fail(self, message):
        QTimer.singleShot(0, lambda path=self._path: self._report_failure(path, message))

    def _report_failure(self, path, message):
        if self.active and self._path == path:
            self.stop()
            self.failed.emit(path, message or "The video could not be played.")
