"""One shared copy of the current scene on the graphics card.

Every wall window reads the same textures. Needs Qt.AA_ShareOpenGLContexts to be
set before the QApplication is created (see triptych.app).
"""
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import moderngl
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat

log = logging.getLogger(__name__)
TEXTURE_WIDTH = 4096
SPLATS_PER_ROW = 1024


class SceneStore(QObject):
    """Holds the scene: kind is None, "pano", "points" or "splats"."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        share = QOpenGLContext.globalShareContext()
        if share is None:
            raise RuntimeError("OpenGL context sharing is not available.")
        self._qt_ctx = QOpenGLContext(self)
        self._qt_ctx.setFormat(QSurfaceFormat.defaultFormat())
        self._qt_ctx.setShareContext(share)
        if not self._qt_ctx.create():
            raise RuntimeError("Could not start OpenGL 3.3 on this computer.")
        self._surface = QOffscreenSurface()
        self._surface.setFormat(self._qt_ctx.format())
        self._surface.create()
        with self._current():
            self._ctx = moderngl.create_context()
            self.max_texture = self._ctx.info["GL_MAX_TEXTURE_SIZE"]
        self.kind = None
        self.textures = []
        self.video = None  # the YUV details of the current frame; None for RGB
        self.count = 0
        self._signature = None
        self.sorter = DepthSorter(self)
        self.sorter.ready.connect(self.changed)

    @contextmanager
    def _current(self):
        if not self._qt_ctx.makeCurrent(self._surface):
            raise RuntimeError("Could not use the graphics card.")
        try:
            yield
        finally:
            self._qt_ctx.doneCurrent()

    def _replace(self, textures, kind, count=0, signature=None):
        for texture in self.textures:
            texture.release()
        self.textures, self.kind, self.count, self._signature = textures, kind, count, signature

    def _texture(self, data, components, dtype="f1"):
        height, width = data.shape[:2]
        return self._ctx.texture((width, height), components, np.ascontiguousarray(data), alignment=1, dtype=dtype)

    def _pano_texture(self, data, components, dtype="f1"):
        texture = self._texture(data, components, dtype)
        texture.repeat_x, texture.repeat_y = True, False
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return texture

    def clear(self):
        with self._current():
            self._replace([], None)
        self.changed.emit()

    def set_image(self, pixels):
        with self._current():
            texture = self._pano_texture(pixels, 3)
            texture.build_mipmaps()  # stops fine detail from shimmering
            texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            texture.anisotropy = 8.0
            self.video = None
            self._replace([texture], "pano")
            self._ctx.finish()
        self.changed.emit()

    def set_video_frame(self, frame):
        """frame: triptych.video.Frame. Reuses the textures when the size is unchanged."""
        signature = tuple((p.shape, str(p.dtype)) for p in frame.planes)
        with self._current():
            if signature == self._signature:
                for texture, plane in zip(self.textures, frame.planes):
                    texture.write(np.ascontiguousarray(plane), alignment=1)
            else:
                largest = max(max(p.shape[:2]) for p in frame.planes)
                if largest > self.max_texture:
                    raise ValueError(f"The video is too large for this graphics card ({largest} pixels).")
                textures = [
                    self._pano_texture(p, p.shape[2] if p.ndim == 3 else 1, "nu2" if p.dtype == np.uint16 else "f1")
                    for p in frame.planes
                ]
                self._replace(textures, "pano", signature=signature)
            self.video = frame.colour
            self._ctx.finish()
        self.changed.emit()

    def set_points(self, positions, colours):
        with self._current():
            data = np.zeros((*self._grid(len(positions), TEXTURE_WIDTH), 4), dtype="f4")
            data.reshape(-1, 4)[:len(positions), :3] = positions
            textures = [self._texture(data, 4, "f4"), self._texture(self._colour_grid(colours), 3)]
            for texture in textures:
                texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._replace(textures, "points", len(positions))
            self._ctx.finish()
        self.changed.emit()

    def set_point_colours(self, colours):
        if self.kind != "points":
            return
        with self._current():
            self.textures[1].write(self._colour_grid(colours), alignment=1)
            self._ctx.finish()
        self.changed.emit()

    def set_splats(self, splats):
        with self._current():
            count = len(splats.positions)
            rows, _ = self._grid(count, SPLATS_PER_ROW)
            data = np.zeros((rows, SPLATS_PER_ROW * 3, 4), dtype="f4")
            flat = data.reshape(-1, 12)[:count]
            flat[:, 0:3] = splats.positions
            flat[:, 3:9] = splats.covariance
            rgba = splats.rgba.astype("f4")
            flat[:, 9] = rgba[:, 0] * 256 + rgba[:, 3]
            flat[:, 10:12] = rgba[:, 1:3]
            texture = self._texture(data, 4, "f4")
            texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._replace([texture], "splats", count)
            self._ctx.finish()
        self.sorter.set_positions(splats.positions)
        self.changed.emit()

    def _grid(self, count, width):
        rows = max(1, math.ceil(count / width))
        if rows > self.max_texture:
            raise ValueError("The scene has too many points for this graphics card.")
        return rows, width

    def _colour_grid(self, colours):
        data = np.zeros((*self._grid(len(colours), TEXTURE_WIDTH), 3), dtype="u1")
        data.reshape(-1, 3)[:len(colours)] = colours
        return data

    def shutdown(self):
        self.sorter.shutdown()
        with self._current():
            self._replace([], None)


def back_to_front(positions, eye):
    """Order splats by distance from the eye, furthest first.

    Distance (not depth) means looking around needs no new sort, and walls that
    share a viewpoint can share one sort.
    """
    offset = positions - np.asarray(eye, dtype="f4")
    return np.argsort(-np.einsum("ij,ij->i", offset, offset)).astype("u4")


class DepthSorter(QObject):
    """Sorts on background threads, so big scenes do not freeze the controls."""
    ready = Signal()
    _done = Signal(object)

    RESORT_DISTANCE = 0.01

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sort")
        self._done.connect(self._finish)
        self._positions = None
        self._generation = 0
        self._reset()

    def _reset(self):
        self._results = {}  # key -> (eye, order)
        self._busy = {}     # key -> eye being sorted

    def set_positions(self, positions):
        self._positions = positions
        self._generation += 1
        self._reset()

    def order(self, key, eye):
        """Best order so far (or None). Starts a new sort if the eye has moved."""
        eye = np.asarray(eye, dtype="f4")
        result = self._results.get(key)
        stale = result is None or np.linalg.norm(result[0] - eye) > self.RESORT_DISTANCE
        if stale and key not in self._busy and self._positions is not None:
            self._busy[key] = eye
            self._pool.submit(self._work, self._generation, key, self._positions, eye)
        return None if result is None else result[1]

    def _work(self, generation, key, positions, eye):
        try:
            order = back_to_front(positions, eye)
        except Exception:
            log.exception("Sorting failed")
            return
        self._done.emit((generation, key, eye, order))

    def _finish(self, result):
        generation, key, eye, order = result
        if generation != self._generation:
            return
        self._busy.pop(key, None)
        self._results[key] = (eye, order)
        self.ready.emit()

    def shutdown(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
