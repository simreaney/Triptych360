"""One wall: a window that draws the shared scene from its own angle."""
import math

import moderngl
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import camera as cam
from . import shaders


class ViewState:
    """What every wall needs to know. Shared and owned by the controller."""

    def __init__(self):
        self.camera = cam.Camera()
        self.wall_angle = 90.0
        self.joined = True
        self.aspect = None        # None fills the window
        self.model_view = "orbit"
        self.up_axis = "y"
        self.point_radius = 0.003


class WallView(QOpenGLWidget):
    dragged = Signal(float, float)
    scrolled = Signal(float)

    def __init__(self, title, offset_steps, store, state):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(800, 800)
        self.offset_steps = offset_steps
        self.store = store
        self.state = state
        self.ctx = None
        self._order_vbo = None
        self._order = None
        self._splat_vao = None
        self._last_mouse = None
        store.changed.connect(self.update)

    # ------------------------------------------------------------ drawing

    def initializeGL(self):
        self.ctx = moderngl.create_context()
        self._order_vbo = self._order = self._splat_vao = None
        make = self.ctx.program
        self.pano_prog = make(vertex_shader=shaders.PANO_VERTEX, fragment_shader=shaders.PANO_FRAGMENT)
        self.point_prog = make(vertex_shader=shaders.POINT_VERTEX, fragment_shader=shaders.POINT_FRAGMENT)
        self.splat_prog = make(vertex_shader=shaders.SPLAT_VERTEX, fragment_shader=shaders.SPLAT_FRAGMENT)
        self.pano_vao = self.ctx.vertex_array(self.pano_prog, [])
        self.point_vao = self.ctx.vertex_array(self.point_prog, [])
        for i in range(3):
            self.pano_prog[f"tex{i}"].value = i
        self.point_prog["positions"].value = 0
        self.point_prog["colours"].value = 1
        self.splat_prog["splats"].value = 0

    def paintGL(self):
        if self.ctx is None:
            return
        ratio = self.devicePixelRatioF()
        width, height = round(self.width() * ratio), round(self.height() * ratio)
        fbo = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        fbo.use()
        fbo.viewport = (0, 0, width, height)
        fbo.depth_mask = True
        fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        view = cam.fit_viewport(width, height, self.state.aspect)
        fbo.viewport = view
        draw = {"pano": self._draw_pano, "points": self._draw_points, "splats": self._draw_splats}.get(self.store.kind)
        if draw:
            draw(view[2], view[3])

    def _pose(self, mode):
        s = self.state
        return cam.wall_pose(s.camera, self.offset_steps, s.wall_angle, s.joined, mode)

    def _draw_pano(self, width, height):
        rot, _ = self._pose("inside")
        prog, video = self.pano_prog, self.store.video
        for unit, texture in enumerate(self.store.textures):
            texture.use(unit)
        prog["layout_mode"].value = video.layout if video else 0
        prog["swap_uv"].value = bool(video and video.swap_uv)
        prog["full_range"].value = bool(video and video.full_range)
        prog["bt601"].value = bool(video and video.bt601)
        prog["sample_scale"].value = video.scale if video else 1.0
        prog["rot"].write(rot.T.astype("f4").tobytes())
        prog["tan_half"].value = math.tan(math.radians(self.state.camera.fov) / 2)
        prog["aspect"].value = width / height
        self.pano_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def _model_matrices(self, prog, width, height):
        """Set the view and projection; return the eye position in the model's own axes."""
        orbit = self.state.model_view == "orbit"
        rot, eye = self._pose("orbit" if orbit else "inside")
        model = cam.UP_AXES[self.state.up_axis]
        prog["view"].write(cam.view_matrix(rot, eye, model).T.astype("f4").tobytes())
        prog["proj"].write(cam.projection_matrix(self.state.camera.fov, width / height).T.astype("f4").tobytes())
        return model.T @ eye

    def _draw_points(self, width, height):
        prog = self.point_prog
        self._model_matrices(prog, width, height)
        prog["radius"].value = self.state.point_radius
        prog["viewport_width"].value = float(width)
        # Without PROGRAM_POINT_SIZE, OpenGL ignores gl_PointSize completely.
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        for unit, texture in enumerate(self.store.textures):
            texture.use(unit)
        self.point_vao.render(moderngl.POINTS, vertices=self.store.count)
        self.ctx.disable(moderngl.DEPTH_TEST)

    def _draw_splats(self, width, height):
        prog = self.splat_prog
        eye = self._model_matrices(prog, width, height)
        key = self.offset_steps if self.state.model_view == "orbit" else "shared"
        order = self.store.sorter.order(key, eye)
        if order is None or len(order) != self.store.count:
            return  # the first sort is still running; it triggers a repaint
        if order is not self._order:
            if self._order_vbo is None or self._order_vbo.size != order.nbytes:
                if self._splat_vao is not None:
                    self._splat_vao.release()
                    self._order_vbo.release()
                self._order_vbo = self.ctx.buffer(order, dynamic=True)
                self._splat_vao = self.ctx.vertex_array(prog, [(self._order_vbo, "1u4 /i", "in_index")])
            else:
                self._order_vbo.write(order)
            self._order = order
        prog["viewport"].value = (float(width), float(height))
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.store.textures[0].use(0)
        self._splat_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.store.count)
        self.ctx.disable(moderngl.BLEND)

    def grab_pixels(self):
        """The current picture as a height x width x 3 array (used by the tests)."""
        image = self.grabFramebuffer().convertToFormat(QImage.Format.Format_RGB888)
        data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        return data[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()

    # ------------------------------------------------------------ window and mouse

    def set_fullscreen_on(self, screen):
        """Fill this monitor, or return to a normal window when screen is None."""
        if screen is None:
            if self.windowFlags() & Qt.FramelessWindowHint:
                self.setWindowFlag(Qt.FramelessWindowHint, False)
                self.unsetCursor()
                self.showNormal()
                self.resize(800, 800)
            self.show()
            return
        if self.isFullScreen() and self.geometry() == screen.geometry():
            return
        self.setWindowFlag(Qt.FramelessWindowHint, True)
        self.setCursor(Qt.BlankCursor)
        self.setGeometry(screen.geometry())
        self.showFullScreen()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._last_mouse = event.position()

    def mouseMoveEvent(self, event):
        if self._last_mouse is not None and event.buttons() & Qt.LeftButton:
            delta = event.position() - self._last_mouse
            self._last_mouse = event.position()
            self.dragged.emit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event):
        self._last_mouse = None

    def wheelEvent(self, event):
        self.scrolled.emit(event.angleDelta().y())
