"""The control window: owns the camera, the scene, the walls and the settings."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QPushButton,
    QSlider, QSpinBox, QTabBar, QTabWidget, QVBoxLayout, QWidget,
)

from . import camera as cam
from . import loaders, monitors, settings
from .gpu import SceneStore
from .spacemouse import SpaceMouse
from .video import VideoPlayer
from .viewer import ViewState, WallView
from .widgets import DragPad, MonitorBadge, SeekSlider

log = logging.getLogger(__name__)

ASPECTS = [("Fill window", "window", None), ("1:1 Square", "1:1", 1.0), ("16:9 Widescreen", "16:9", 16 / 9)]
MODEL_VIEWS = [("Around the model", "orbit"), ("Fly inside", "fly")]
COLOURS = [("Automatic", "auto"), ("Original colours", "original"), ("Height", "height"), ("Intensity", "intensity")]
UP_AXES = [("Automatic", "auto"), ("Z is up", "z"), ("Y is up", "y"), ("Y is down", "-y")]

IDLE_SECONDS = 5.0
AUTO_ROTATE_SPEED = 1.9   # degrees per second
SPACEMOUSE_SPEED = 94.0   # degrees per second at full tilt
FLY_SPEED = 0.35          # scene radii per second
DRAG_SPEED = 0.2          # degrees per pixel
KEY_STEP = 2.0            # degrees per key press

LOOK_KEYS = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}
FLY_KEYS = {  # right, up, forward
    Qt.Key_W: (0, 0, 1), Qt.Key_S: (0, 0, -1), Qt.Key_A: (-1, 0, 0),
    Qt.Key_D: (1, 0, 0), Qt.Key_E: (0, 1, 0), Qt.Key_Q: (0, -1, 0),
}

STYLE = """
QWidget { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; font-size: 13px; }
QPushButton { background-color: #007AFF; color: #FFFFFF; border: none; border-radius: 6px;
              padding: 7px 14px; font-weight: 500; }
QPushButton:hover { background-color: #0069D9; }
QPushButton:pressed { background-color: #0056B3; }
QPushButton:focus { border: 2px solid #003E80; padding: 5px 12px; }
QPushButton:disabled { background-color: #C7C7CC; color: #55555A; }
QLabel#TitleLabel { font-size: 14px; font-weight: 600; }
QLabel#TitleLabel[error="true"] { color: #C62828; }
QLabel#DragPad { border: 2px dashed #8E8E93; border-radius: 8px; color: #6C6C70; }
QLabel#Hint { color: #6C6C70; font-size: 12px; }
"""


def clock(milliseconds):
    seconds = max(0, milliseconds) // 1000
    hours, rest = divmod(seconds, 3600)
    return (f"{hours}:{rest // 60:02d}" if hours else f"{rest // 60}") + f":{rest % 60:02d}"


class MainWindow(QMainWindow):
    _loaded = Signal(int, str, object, object)  # token, path, result, error

    def __init__(self, settings_path, legacy_settings_path=None):
        super().__init__()
        self.setWindowTitle("Triptych360 Controller")
        self.settings_path = settings_path
        self.config = settings.load(settings_path, legacy_settings_path)
        cfg = self.config

        self.state = ViewState()
        self.state.camera = cam.Camera(cfg["yaw"], cfg["pitch"], cfg["fov"], np.array(cfg["position"], dtype=float))
        self.state.wall_angle = cfg["wall_angle"]
        self.state.joined = cfg["joined"]
        self.state.aspect = {key: value for _, key, value in ASPECTS}[cfg["aspect_ratio_mode"]]
        self.state.model_view = cfg["model_view"]

        self.store = SceneStore(self)
        self.scene = None        # the loaded Panorama, PointCloud or Splats; None for video
        self.media_path = None   # what is on the walls now
        self.walls = []
        self.idle_seconds = 0.0
        self._keys_down = set()
        self._token = 0
        self._restore_view = False
        self._failures = 0
        self._playing_item = None
        self._badges = []
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="load")
        self._loaded.connect(self._on_loaded)

        self.video = VideoPlayer(self.store.set_video_frame, self)
        self.video.set_volume(cfg["volume"], cfg["muted"])
        self.video.first_frame.connect(self._on_video_started)
        self.video.failed.connect(self._on_failed)
        self.video.position_changed.connect(self._show_video_position)
        self.video.playing_changed.connect(lambda on: self.play_btn.setText("Pause" if on else "Play"))
        self.video.ended.connect(self._on_video_ended)

        self.spacemouse = SpaceMouse()

        self._save_timer = QTimer(self, singleShot=True, interval=2000)
        self._save_timer.timeout.connect(self.save_settings)
        self._playlist_timer = QTimer(self, singleShot=True)
        self._playlist_timer.timeout.connect(lambda: self.playlist_step(1))
        self._seek_timer = QTimer(self, singleShot=True, interval=80)
        self._seek_timer.timeout.connect(lambda: self.video.seek(self.seek_slider.value()))

        self._build_ui()
        self._create_walls()
        self._refresh_monitors()
        self._limit_zoom()
        self._update_3d_controls()

        app = QGuiApplication.instance()
        app.screenAdded.connect(self._monitors_changed)
        app.screenRemoved.connect(self._monitors_changed)
        app.focusWindowChanged.connect(lambda _: self._keys_down.clear())

        self._last_tick = time.monotonic()
        self._tick_timer = QTimer(self, interval=16, timerType=Qt.PreciseTimer)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start()
        QTimer.singleShot(300, self._start_up)

    # ------------------------------------------------------------ building the window

    def _build_ui(self):
        self.setStyleSheet(STYLE)
        layout = QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        self.info_lbl = QLabel("No media or 3D model loaded.", objectName="TitleLabel")
        self.info_lbl.setAlignment(Qt.AlignCenter)
        self.info_lbl.setWordWrap(True)
        layout.addWidget(self.info_lbl)

        row = QHBoxLayout()
        self.load_btn = self._button("Load Media / 3D Model", self.load_media_prompt)
        self.show_btn = self._button("Show Walls", self.show_walls)
        row.addWidget(self.load_btn, 2)
        row.addWidget(self.show_btn, 1)
        layout.addLayout(row)

        row = QHBoxLayout()
        self.play_btn = self._button("Play", self.video.toggle)
        self.seek_slider = SeekSlider()
        self.seek_slider.sliderMoved.connect(lambda _: self._seek_timer.isActive() or self._seek_timer.start())
        self.time_lbl = QLabel("0:00 / 0:00")
        self.mute_cb = QCheckBox("Mute", checked=self.config["muted"])
        self.volume_slider = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=self.config["volume"])
        self.volume_slider.setFixedWidth(80)
        self.volume_slider.setAccessibleName("Volume")
        self.mute_cb.toggled.connect(self._volume_changed)
        self.volume_slider.valueChanged.connect(self._volume_changed)
        row.addWidget(self.play_btn)
        row.addWidget(self.seek_slider, 1)
        for widget in (self.time_lbl, self.mute_cb, self.volume_slider):
            row.addWidget(widget)
        layout.addLayout(row)
        self._video_controls = (self.play_btn, self.seek_slider)

        self.pad = DragPad()
        self.pad.dragged.connect(self._drag)
        self.pad.scrolled.connect(self._scroll)
        layout.addWidget(self.pad, 1)
        self.camera_lbl = QLabel("", objectName="Hint")
        self.camera_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.camera_lbl)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._walls_tab(), "Walls")
        self.tabs.addTab(self._model_tab(), "3D Data")
        self.tabs.addTab(self._playlist_tab(), "Playlist")
        layout.addWidget(self.tabs)

        hint = QLabel("Arrows: look  |  + and -: zoom  |  R: reset  |  Space: play or pause\n"
                      "Page Up / Page Down: playlist  |  W A S D Q E: fly  |  Esc: leave kiosk mode", objectName="Hint")
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.resize(560, 700)
        self._set_video_controls(False)

        # Mouse clicks must not leave a button holding the keyboard. Tab still works.
        for widget in container.findChildren(QWidget):
            if isinstance(widget, (QAbstractButton, QComboBox, QSlider, QTabBar)):
                widget.setFocusPolicy(Qt.TabFocus)
            widget.installEventFilter(self)
        self.installEventFilter(self)

    def _button(self, text, action):
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda: action())
        return button

    def _combo(self, options, setting, action):
        """options: (label, value) pairs. Saves the choice and then calls action()."""
        combo = QComboBox()
        for label, value in options:
            combo.addItem(label, value)
        combo.setCurrentIndex(combo.findData(self.config[setting]))

        def changed():
            self.config[setting] = combo.currentData()
            action()
            self._save_soon()
        combo.currentIndexChanged.connect(changed)
        return combo

    def _walls_tab(self):
        tab = QWidget()
        form = QFormLayout(tab)
        self.screens_combo = self._combo([("2 Screens", 2), ("3 Screens", 3)], "num_screens", self._screens_changed)
        self.aspect_combo = self._combo([(a, b) for a, b, _ in ASPECTS], "aspect_ratio_mode", self._aspect_changed)
        form.addRow("Screens:", self.screens_combo)
        form.addRow("Picture shape:", self.aspect_combo)

        self.angle_spin = QDoubleSpinBox(minimum=30, maximum=120, decimals=1, suffix="°", value=self.state.wall_angle)
        self.angle_spin.setToolTip("How far you turn from one wall to face the next. 90° for a square room.")
        self.angle_spin.valueChanged.connect(self._angle_changed)
        form.addRow("Angle between walls:", self.angle_spin)
        self.joined_cb = QCheckBox("Keep walls joined when zooming", checked=self.state.joined)
        self.joined_cb.toggled.connect(self._joined_changed)
        form.addRow(self.joined_cb)
        self.auto_rotate_cb = QCheckBox("Auto-rotate when idle", checked=self.config["auto_rotate"])
        self.auto_rotate_cb.toggled.connect(self._auto_rotate_changed)
        form.addRow(self.auto_rotate_cb)

        self.kiosk_cb = QCheckBox("Kiosk Mode (fill the monitors)", checked=self.config["frameless"])
        self.kiosk_cb.toggled.connect(self._kiosk_changed)
        form.addRow(self.kiosk_cb)
        self.kiosk_lbl = QLabel("", objectName="Hint")
        self.kiosk_lbl.setWordWrap(True)
        form.addRow(self.kiosk_lbl)
        self.monitor_box = QWidget()
        self.monitor_form = QFormLayout(self.monitor_box)
        self.monitor_form.setContentsMargins(0, 0, 0, 0)
        self.monitor_combos = []
        form.addRow(self.monitor_box)
        form.addRow(self._button("Identify Monitors", self.identify_monitors))
        return tab

    def _model_tab(self):
        tab = QWidget()
        form = QFormLayout(tab)
        self.model_view_combo = self._combo(MODEL_VIEWS, "model_view", self._model_view_changed)
        self.colour_combo = self._combo(COLOURS, "point_colour", self._recolour)
        self.up_combo = self._combo(UP_AXES, "up_axis", self._up_axis_changed)
        self.size_slider = QSlider(Qt.Horizontal, minimum=10, maximum=400, value=self.config["point_size"])
        self.size_slider.valueChanged.connect(self._point_size_changed)
        form.addRow("View:", self.model_view_combo)
        form.addRow("Point colour:", self.colour_combo)
        form.addRow("Point size:", self.size_slider)
        form.addRow("Which way is up:", self.up_combo)
        return tab

    def _playlist_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.playlist = QListWidget()
        self.playlist.setDragDropMode(QAbstractItemView.InternalMove)
        self.playlist.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.playlist.setMinimumHeight(90)
        for path in self.config["playlist"]:
            self._add_to_playlist(path)
        self.playlist.itemDoubleClicked.connect(self._play_item)
        self.playlist.model().rowsMoved.connect(self._save_soon)
        layout.addWidget(self.playlist)
        row = QHBoxLayout()
        row.addWidget(self._button("Add Files", self._playlist_add_prompt))
        row.addWidget(self._button("Remove", self._playlist_remove))
        layout.addLayout(row)
        row = QHBoxLayout()
        self.playlist_cb = QCheckBox("Play the list", checked=self.config["playlist_on"])
        self.playlist_cb.toggled.connect(self._playlist_toggled)
        self.seconds_spin = QSpinBox(minimum=3, maximum=3600, suffix=" seconds", value=self.config["playlist_seconds"])
        self.seconds_spin.valueChanged.connect(self._playlist_seconds_changed)
        row.addWidget(self.playlist_cb)
        row.addStretch()
        row.addWidget(QLabel("Images and 3D stay for:"))
        row.addWidget(self.seconds_spin)
        layout.addLayout(row)
        layout.addWidget(QLabel("Videos play once, all the way through.", objectName="Hint"))
        return tab

    # ------------------------------------------------------------ messages and settings

    def message(self, text, error=False):
        self.info_lbl.setText(text)
        self.info_lbl.setProperty("error", error)
        self.info_lbl.style().polish(self.info_lbl)
        if error:
            log.error(text)

    def _save_soon(self, *_):
        self._save_timer.start()

    def save_settings(self):
        camera = self.state.camera
        self.config.update(
            yaw=float(camera.yaw), pitch=float(camera.pitch), fov=float(camera.fov),
            position=[float(v) for v in camera.position], playlist=self.playlist_paths())
        return settings.save(self.settings_path, self.config)

    # ------------------------------------------------------------ walls and monitors

    def _create_walls(self):
        for wall in self.walls:
            wall.blockSignals(True)
            wall.close()
            wall.deleteLater()
        self.walls = []
        for title, steps in cam.WALLS[self.config["num_screens"]]:
            wall = WallView(title, steps, self.store, self.state)
            wall.dragged.connect(self._drag)
            wall.scrolled.connect(self._scroll)
            wall.installEventFilter(self)
            self.walls.append(wall)

    def _monitor_keys(self):
        return [monitors.monitor_key(s.name(), s.geometry().x(), s.geometry().y()) for s in QGuiApplication.screens()]

    def _refresh_monitors(self):
        """Rebuild the list of walls and the monitors they can use."""
        while self.monitor_form.rowCount():
            self.monitor_form.removeRow(0)
        self.monitor_combos = []
        for wall in self.walls:
            title = wall.windowTitle()
            combo = QComboBox()
            combo.setFocusPolicy(Qt.TabFocus)
            combo.installEventFilter(self)
            combo.addItem("Automatic", "")
            for i, (screen, key) in enumerate(zip(QGuiApplication.screens(), self._monitor_keys()), 1):
                size = screen.size()
                combo.addItem(f"Monitor {i}: {screen.name()} ({size.width()} x {size.height()})", key)
            saved = self.config["monitors"].get(title, "")
            if saved and combo.findData(saved) < 0:
                combo.addItem("Not connected", saved)
            combo.setCurrentIndex(max(0, combo.findData(saved)))
            combo.currentIndexChanged.connect(lambda _, t=title, c=combo: self._monitor_chosen(t, c.currentData()))
            self.monitor_combos.append(combo)
            self.monitor_form.addRow(title.replace(" Wall View", "").replace(" View", "") + ":", combo)

    def _monitor_chosen(self, title, key):
        self.config["monitors"][title] = key
        self._save_soon()
        if self.config["frameless"]:
            self._place_walls()

    def _monitors_changed(self, *_):
        self._refresh_monitors()
        if self.config["frameless"] and self.store.kind:
            self._place_walls()

    def identify_monitors(self):
        for i, screen in enumerate(QGuiApplication.screens(), 1):
            badge = MonitorBadge(f"Monitor {i}", screen)
            badge.show()
            self._badges.append(badge)
            QTimer.singleShot(3000, badge.close)
        QTimer.singleShot(3100, self._badges.clear)

    def show_walls(self):
        """Open every wall window, including any that were closed."""
        self._place_walls()

    def _place_walls(self):
        self.kiosk_lbl.setText("")
        if not self.config["frameless"]:
            for wall in self.walls:
                wall.set_fullscreen_on(None)
            return
        screens = QGuiApplication.screens()
        here = screens.index(self.screen()) if self.screen() in screens else 0
        choices = [self.config["monitors"].get(w.windowTitle(), "") for w in self.walls]
        places = monitors.assign(choices, self._monitor_keys(), here)
        for wall, place in zip(self.walls, places):
            wall.set_fullscreen_on(None if place is None else screens[place])
        if None in places:
            self.kiosk_lbl.setText(
                f"Only {len(places) - places.count(None)} of {len(places)} walls have a monitor. "
                "The rest are normal windows.")
        elif here in places:
            self.kiosk_lbl.setText("A wall is covering these controls. Press Esc to get them back.")

    def _screens_changed(self):
        was_open = any(w.isVisible() for w in self.walls)
        self._create_walls()
        self._refresh_monitors()
        self._limit_zoom()
        if was_open:
            self._place_walls()

    def _aspect_changed(self):
        self.state.aspect = {key: value for _, key, value in ASPECTS}[self.config["aspect_ratio_mode"]]
        self._redraw()

    def _angle_changed(self, value):
        self.config["wall_angle"] = self.state.wall_angle = value
        self.state.camera.zoom_to(value, self._max_fov())
        self._view_changed()

    def _joined_changed(self, on):
        self.config["joined"] = self.state.joined = on
        self._limit_zoom()
        self._view_changed()

    def _kiosk_changed(self, on):
        self.config["frameless"] = on
        self._save_soon()
        if self.store.kind or any(w.isVisible() for w in self.walls):
            self._place_walls()

    def leave_kiosk(self):
        self.kiosk_cb.setChecked(False)
        self.show()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------ camera

    def _max_fov(self):
        return cam.max_fov(self.config["num_screens"], self.state.joined)

    def _limit_zoom(self):
        self.state.camera.zoom_to(self.state.camera.fov, self._max_fov())

    def _redraw(self):
        for wall in self.walls:
            wall.update()
        camera = self.state.camera
        yaw = (camera.yaw + 180) % 360 - 180
        self.camera_lbl.setText(
            f"Pitch: {camera.pitch:+.1f}°  |  Yaw: {yaw:+.1f}°  |  Zoom (field of view): {camera.fov:.0f}°"
            if self.store.kind else "")

    def _view_changed(self):
        """Call after anything the user did to the view."""
        self.idle_seconds = 0.0
        self._save_soon()
        self._redraw()

    def _drag(self, dx, dy):
        if self.store.kind:
            self.state.camera.look(dx * DRAG_SPEED, -dy * DRAG_SPEED)
            self._view_changed()

    def _scroll(self, delta):
        self._zoom(-delta * 0.05)

    def _zoom(self, degrees):
        if self.store.kind:
            self.state.camera.zoom_to(self.state.camera.fov + degrees, self._max_fov())
            self._view_changed()

    def reset_view(self):
        camera = self.state.camera
        camera.yaw = camera.pitch = 0.0
        camera.position = np.zeros(3)
        camera.zoom_to(self.state.wall_angle, self._max_fov())
        self._view_changed()

    def _auto_rotate_changed(self, on):
        self.config["auto_rotate"] = on
        self.idle_seconds = 0.0
        self._save_soon()

    def _flying(self):
        return self.store.kind in ("points", "splats") and self.state.model_view == "fly"

    def _tick(self):
        now = time.monotonic()
        dt, self._last_tick = min(now - self._last_tick, 0.1), now
        moving = self.spacemouse.read()
        if not self.store.kind:
            return
        camera = self.state.camera
        if moving:
            x, y, z, roll, pitch = moving
            camera.look(-roll * SPACEMOUSE_SPEED * dt, -pitch * SPACEMOUSE_SPEED * dt)
            if self._flying():
                camera.move(*(v * FLY_SPEED * dt for v in (x, z, y)))
            self._view_changed()
        if self._keys_down and self._flying():
            fast = 4 if QGuiApplication.keyboardModifiers() & Qt.ShiftModifier else 1
            step = np.sum([FLY_KEYS[k] for k in self._keys_down], axis=0) * FLY_SPEED * fast * dt
            camera.move(*step)
            self._view_changed()
        self.idle_seconds += dt
        if self.config["auto_rotate"] and self.idle_seconds > IDLE_SECONDS:
            camera.look(-AUTO_ROTATE_SPEED * dt, 0)
            self._redraw()

    # ------------------------------------------------------------ keyboard

    def eventFilter(self, watched, event):
        if event.type() == QEvent.KeyPress:
            return self._key_pressed(watched, event)
        if event.type() == QEvent.KeyRelease and not event.isAutoRepeat():
            self._keys_down.discard(event.key())
        return super().eventFilter(watched, event)

    def _key_pressed(self, watched, event):
        if QApplication.activePopupWidget():
            return False
        key = event.key()
        if key == Qt.Key_Escape:
            if self.config["frameless"]:
                self.leave_kiosk()
                return True
            return False
        # Let controls that need the keyboard keep it.
        if isinstance(watched, (QAbstractSpinBox, QLineEdit, QAbstractItemView, QSlider, QTabBar)):
            return False
        if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return False
        if key == Qt.Key_Space:
            if isinstance(watched, (QAbstractButton, QComboBox)):
                return False
            self.video.toggle()
        elif key == Qt.Key_PageDown:
            self.playlist_step(1)
        elif key == Qt.Key_PageUp:
            self.playlist_step(-1)
        elif not self.store.kind:
            return False
        elif key in LOOK_KEYS:
            yaw, pitch = LOOK_KEYS[key]
            self.state.camera.look(yaw * KEY_STEP, pitch * KEY_STEP)
            self._view_changed()
        elif key in (Qt.Key_Plus, Qt.Key_Equal):
            self._zoom(-5)
        elif key in (Qt.Key_Minus, Qt.Key_Underscore):
            self._zoom(5)
        elif key == Qt.Key_R:
            self.reset_view()
        elif key in FLY_KEYS and self._flying():
            self._keys_down.add(key)
        else:
            return False
        return True

    # ------------------------------------------------------------ loading

    def _start_up(self):
        if self.media_path or self._token:
            return  # something was loaded already
        if self.playlist_cb.isChecked() and self.playlist.count():
            self.playlist_step(1)
        elif self.config["last_media"]:
            path = self.config["last_media"]
            if Path(path).exists():
                self.load_media_file(path, restore_view=True)
            else:
                self.message(f"Cannot find {Path(path).name}. Is its drive connected?", error=True)

    def load_media_prompt(self):
        paths = self._choose_files(QFileDialog.getOpenFileName)
        if paths:
            self.playlist_cb.setChecked(False)
            self.load_media_file(paths)

    def _choose_files(self, dialog):
        folder = str(Path(self.config["last_media"]).parent) if self.config["last_media"] else ""
        types = " ".join(f"*{t} *{t.upper()}" for t in loaders.ALL_TYPES)
        return dialog(self, "Open 360 Media / 3D Data", folder, f"Media and 3D ({types})")[0]

    def load_media_file(self, path, restore_view=False):
        """Load in the background. The old scene stays up until the new one is ready."""
        path = str(path)
        self._token += 1
        self._restore_view = restore_view
        self._playlist_timer.stop()
        kind = loaders.kind_of(path)
        if not Path(path).is_file():
            self._on_failed(path, "The file was not found.")
        elif kind is None:
            self._on_failed(path, "This file type is not supported.")
        elif kind == "video":
            self.message(f"Loading {Path(path).name}...")
            self.video.open(path, loop=not self.playlist_cb.isChecked())
        else:
            self.message(f"Loading {Path(path).name}...")
            self.video.stop()
            self._set_video_controls(False)
            self._pool.submit(self._load_in_background, self._token, path, self.store.max_texture)

    def _load_in_background(self, token, path, max_texture):
        if token != self._token:
            return  # the user has already chosen something else
        try:
            result, error = loaders.load(path, max_texture), None
        except MemoryError:
            result, error = None, "There is not enough memory for this file."
        except Exception as e:
            log.exception("Could not load %s", path)
            result, error = None, str(e) or type(e).__name__
        self._loaded.emit(token, path, result, error)

    def _on_loaded(self, token, path, result, error):
        if token != self._token:
            return
        if error is None:
            try:
                note = self._show_scene(result)
            except Exception as e:
                log.exception("Could not show %s", path)
                error = str(e) or type(e).__name__
        if error is not None:
            self._on_failed(path, error)
        else:
            self._scene_ready(path, note)

    def _show_scene(self, scene):
        self.scene = scene
        if isinstance(scene, loaders.Panorama):
            self.store.set_image(scene.pixels)
            return "Image"
        self.state.up_axis = self._up_axis()
        if isinstance(scene, loaders.Splats):
            self.store.set_splats(scene)
            shown, name = len(scene.positions), "Gaussian splats"
        else:
            self._apply_point_size()
            self.store.set_points(scene.positions, self._point_colours())
            shown, name = len(scene.positions), "Point cloud"
        thinned = f", showing {shown:,} of {scene.total:,}" if shown < scene.total else f", {shown:,} points"
        return name + thinned

    def _on_video_started(self, path):
        self.scene = None
        self._set_video_controls(True)
        self._scene_ready(path, "Video")

    def _on_video_ended(self):
        if self.playlist_cb.isChecked():
            self.playlist_step(1)
        else:  # the playlist was switched off during this video
            self.video.toggle()

    def _scene_ready(self, path, description):
        self.media_path = self.config["last_media"] = path
        self._failures = 0
        if self._restore_view:
            self._limit_zoom()
        else:
            self.reset_view()
        spacemouse = "  |  SpaceMouse ✅" if self.spacemouse.connected else ""
        self.message(f"{Path(path).name} ({description}){spacemouse}")
        self._update_3d_controls()
        self._place_walls()
        self._view_changed()
        if self.playlist_cb.isChecked() and self.scene is not None:
            self._playlist_timer.start(self.config["playlist_seconds"] * 1000)

    def _on_failed(self, path, reason):
        self.message(f"Could not open {Path(path).name}: {reason}", error=True)
        self._set_video_controls(self.video.active)
        if self.playlist_cb.isChecked():
            self._failures += 1
            if self._failures < self.playlist.count():
                QTimer.singleShot(1000, lambda t=self._token: t == self._token and self.playlist_step(1))
            else:
                self._failures = 0
                self.playlist_cb.setChecked(False)
                self.message("None of the files in the playlist could be opened.", error=True)

    # ------------------------------------------------------------ video controls

    def _set_video_controls(self, on):
        for widget in self._video_controls:
            widget.setEnabled(on)
        if not on:
            self.seek_slider.setRange(0, 0)
            self.time_lbl.setText("0:00 / 0:00")

    def _show_video_position(self, position, length):
        if not self.video.active:
            return
        if self.seek_slider.maximum() != length:
            self.seek_slider.setRange(0, length)
        if self.seek_slider.isSliderDown() or self._seek_timer.isActive():
            position = self.seek_slider.value()
        else:
            self.seek_slider.setValue(position)
        self.time_lbl.setText(f"{clock(position)} / {clock(length)}")

    def _volume_changed(self, *_):
        self.config["volume"], self.config["muted"] = self.volume_slider.value(), self.mute_cb.isChecked()
        self.video.set_volume(self.config["volume"], self.config["muted"])
        self._save_soon()

    # ------------------------------------------------------------ 3D controls

    def _up_axis(self):
        choice = self.config["up_axis"]
        return getattr(self.scene, "up_axis", "y") if choice == "auto" else choice

    def _point_colours(self):
        return loaders.colour_points(self.scene, self.config["point_colour"], self._up_axis())

    def _recolour(self):
        if isinstance(self.scene, loaders.PointCloud):
            self.store.set_point_colours(self._point_colours())

    def _up_axis_changed(self):
        self.state.up_axis = self._up_axis()
        self._recolour()
        self._view_changed()

    def _model_view_changed(self):
        self.state.model_view = self.config["model_view"]
        self._keys_down.clear()
        if self.store.kind in ("points", "splats"):
            self.reset_view()

    def _apply_point_size(self):
        if isinstance(self.scene, loaders.PointCloud):
            base = loaders.default_point_radius(len(self.scene.positions))
            self.state.point_radius = base * self.config["point_size"] / 100

    def _point_size_changed(self, value):
        self.config["point_size"] = value
        self._apply_point_size()
        self._save_soon()
        self._redraw()

    def _update_3d_controls(self):
        is_model = self.scene is not None and not isinstance(self.scene, loaders.Panorama)
        for widget in (self.model_view_combo, self.up_combo):
            widget.setEnabled(is_model)
        for widget in (self.colour_combo, self.size_slider):
            widget.setEnabled(isinstance(self.scene, loaders.PointCloud))

    # ------------------------------------------------------------ playlist

    def playlist_paths(self):
        return [self.playlist.item(i).data(Qt.UserRole) for i in range(self.playlist.count())]

    def _add_to_playlist(self, path):
        item = QListWidgetItem(Path(path).name)
        item.setData(Qt.UserRole, str(path))
        item.setToolTip(str(path))
        self.playlist.addItem(item)

    def _playlist_add_prompt(self):
        for path in self._choose_files(QFileDialog.getOpenFileNames):
            self._add_to_playlist(path)
        self._save_soon()

    def _playlist_remove(self):
        for item in self.playlist.selectedItems():
            if item is self._playing_item:
                self._playing_item = None
            self.playlist.takeItem(self.playlist.row(item))
        self._save_soon()

    def _playlist_toggled(self, on):
        self.config["playlist_on"] = on
        self._save_soon()
        self._playlist_timer.stop()
        if on:
            self._failures = 0
            self.playlist_step(1)

    def _playlist_seconds_changed(self, value):
        self.config["playlist_seconds"] = value
        self._save_soon()
        if self._playlist_timer.isActive():
            self._playlist_timer.start(value * 1000)

    def playlist_step(self, step):
        count = self.playlist.count()
        if not count:
            return
        row = self.playlist.row(self._playing_item) if self._playing_item is not None else -1
        self._play_item(self.playlist.item((row + step) % count if row >= 0 else 0))

    def _play_item(self, item):
        self._playing_item = item
        for i in range(self.playlist.count()):
            row = self.playlist.item(i)
            font = row.font()
            font.setBold(row is item)
            row.setFont(font)
        self.load_media_file(item.data(Qt.UserRole))

    # ------------------------------------------------------------ closing

    def closeEvent(self, event):
        self._tick_timer.stop()
        self._save_timer.stop()
        self._playlist_timer.stop()
        self.save_settings()
        self._token += 1
        self.video.stop()
        self.spacemouse.close()
        self._pool.shutdown(wait=False, cancel_futures=True)
        for wall in self.walls:
            wall.close()
        self.store.shutdown()
        super().closeEvent(event)
