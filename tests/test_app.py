"""Drives the real windows and checks the pixels. Needs a display and OpenGL 3.3."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest

from conftest import pause
from test_loaders import write_las
from triptych import loaders

ROOT = Path(__file__).resolve().parent.parent
CLIP = ROOT / "tests" / "data" / "clip.mp4"


def show(window, wait, path):
    window.load_media_file(path)
    wait(lambda: window.media_path == str(path) or window.info_lbl.property("error"))
    assert not window.info_lbl.property("error"), window.info_lbl.text()


def pose(window, **values):
    for key, value in values.items():
        setattr(window.state.camera, key, value)
    window._redraw()
    pause(30)


def walls(window):
    """Pictures by wall step: -1, 0 and 1."""
    return {w.offset_steps: w.grab_pixels().astype(int) for w in window.walls}


def centre(picture):
    return picture[picture.shape[0] // 2, picture.shape[1] // 2]


@pytest.fixture
def smooth(tmp_path):
    """A smooth panorama: any break between walls shows as a jump in colour."""
    y, x = np.mgrid[0:1024, 0:2048]
    turn = x / 2048 * 2 * np.pi * 3
    pixels = np.stack([127 + 120 * np.sin(turn), 127 + 120 * np.cos(turn), 127 + 120 * np.sin(y / 1024 * 6 * np.pi)], -1)
    Image.fromarray(pixels.astype("u1")).save(tmp_path / "smooth.png")
    return tmp_path / "smooth.png"


@pytest.fixture
def position_map(tmp_path):
    """Red says how far across the photo; green says how far down."""
    pixels = np.zeros((512, 1024, 3), "u1")
    pixels[..., 0] = np.linspace(0, 255, 1024)
    pixels[..., 1] = np.linspace(0, 255, 512)[:, None]
    Image.fromarray(pixels).save(tmp_path / "map.png")
    return tmp_path / "map.png"


@pytest.mark.parametrize("pitch,fov", [(0, 90), (10, 90), (-40, 90), (0, 60), (25, 115)])
def test_walls_join(window, wait, smooth, pitch, fov):
    show(window, wait, smooth)
    pose(window, yaw=20, pitch=pitch, fov=fov)
    p = walls(window)
    assert abs(p[0][:, -1] - p[1][:, 0]).mean() < 3
    assert abs(p[-1][:, -1] - p[0][:, 0]).mean() < 3


def test_wall_contents_and_arrow_keys(window, wait, position_map):
    show(window, wait, position_map)
    p = walls(window)
    assert [round(centre(p[s])[0] / 255, 2) for s in (-1, 0, 1)] == pytest.approx([0.25, 0.5, 0.75], abs=0.02)
    assert window.walls[0].windowTitle() == "Stage Left Wall View" and window.walls[0].offset_steps == 1
    front = window.walls[1]
    for target in (window.load_btn, window.screens_combo, front):  # works wherever the focus is
        for key, channel, sign in ((Qt.Key_Right, 0, 1), (Qt.Key_Left, 0, -1), (Qt.Key_Up, 1, -1), (Qt.Key_Down, 1, 1)):
            window.reset_view()
            before = centre(front.grab_pixels().astype(int))[channel]
            for _ in range(10):
                QTest.keyClick(target, key)
            assert (centre(front.grab_pixels().astype(int))[channel] - before) * sign > 5
    assert window.config["num_screens"] == 3


def test_no_line_behind(window, wait, tmp_path):
    Image.new("RGB", (4096, 2048), (200, 100, 50)).save(tmp_path / "flat.png")
    pixels = np.asarray(Image.open(tmp_path / "flat.png")).copy()
    pixels[:, 1000:3000] = 0
    Image.fromarray(pixels).save(tmp_path / "flat.png")
    show(window, wait, tmp_path / "flat.png")
    pose(window, yaw=180)
    row = window.walls[1].grab_pixels()[400, 300:500].astype(int)
    assert abs(row - [200, 100, 50]).max() <= 2


def test_fixed_shape_is_not_stretched(window, wait, tmp_path):
    y, x = np.mgrid[0:1024, 0:2048]
    lon, lat = (x / 2048 - .5) * 2 * np.pi, (.5 - y / 1024) * np.pi
    spot = np.arccos(np.clip(np.cos(lat) * np.cos(lon), -1, 1)) < .3
    Image.fromarray(np.repeat((spot * 255).astype("u1")[..., None], 3, 2)).save(tmp_path / "spot.png")
    show(window, wait, tmp_path / "spot.png")
    for index in range(3):
        window.aspect_combo.setCurrentIndex(index)
        rows, columns = np.where(window.walls[1].grab_pixels()[..., 0] > 128)
        assert np.ptp(rows) == pytest.approx(np.ptp(columns), abs=3)


def test_view_is_restored(make_window, wait, position_map):
    first = make_window()
    show(first, wait, position_map)
    pose(first, yaw=45.0, pitch=10.0, fov=70.0)
    first.close()
    second = make_window()
    wait(lambda: second.media_path)
    camera = second.state.camera
    assert (camera.yaw, camera.pitch, camera.fov) == (45, 10, 70)


def test_missing_file_is_remembered(make_window, wait, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"version": 2, "last_media": "/gone/film.mp4"}))
    window = make_window()
    wait(lambda: window.info_lbl.property("error"))
    assert "film.mp4" in window.info_lbl.text()
    window.close()
    assert json.loads((tmp_path / "config.json").read_text())["last_media"] == "/gone/film.mp4"


def test_bad_file_keeps_the_old_scene(window, wait, position_map, tmp_path):
    show(window, wait, position_map)
    (tmp_path / "bad.jpg").write_bytes(b"nope")
    window.load_media_file(tmp_path / "bad.jpg")
    wait(lambda: window.info_lbl.property("error"))
    assert window.store.kind == "pano" and window.config["last_media"] == str(position_map)


def test_changing_screens_keeps_the_scene(window, wait, position_map):
    show(window, wait, position_map)
    window.screens_combo.setCurrentIndex(0)
    pause(100)
    assert [w.windowTitle() for w in window.walls] == ["Front View", "Stage Right View"]
    assert centre(window.walls[1].grab_pixels())[0] / 255 == pytest.approx(0.25, abs=0.02)


def test_closed_wall_comes_back(window, wait, position_map):
    show(window, wait, position_map)
    window.walls[1].close()
    window.show_btn.click()
    assert all(w.isVisible() for w in window.walls)


# ---------------------------------------------------------------- video

def test_video_plays_seeks_and_pauses(window, wait):
    show(window, wait, CLIP)
    window.video.toggle()
    window.video.seek(200)
    pause(300)
    p = walls(window)
    np.testing.assert_allclose(centre(p[-1]), [254, 0, 0], atol=6)
    np.testing.assert_allclose(centre(p[1]), [0, 0, 254], atol=6)
    slider = window.seek_slider
    QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(int(slider.width() * 0.8), slider.height() // 2))
    wait(lambda: centre(walls(window)[0])[1] > 240)
    assert not window.video.playing and 2000 < slider.value() < 2800
    QTest.keyClick(window.walls[0], Qt.Key_Space)
    wait(lambda: window.video.playing)


def test_video_loops(window, wait):
    show(window, wait, CLIP)
    window.video.seek(2700)
    wait(lambda: 0 < window.seek_slider.value() < 1000)
    assert window.video.playing


def test_broken_video_reports_an_error(window, wait, tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"nope" * 100)
    window.load_media_file(tmp_path / "bad.mp4")
    wait(lambda: window.info_lbl.property("error"))


# ---------------------------------------------------------------- 3D

def lit(picture):
    return picture.max(-1) > 25


def test_lidar_stands_upright_and_is_visible(window, wait, tmp_path):
    z = np.linspace(0, 10, 400)
    write_las(tmp_path / "pole.las", np.column_stack([0 * z, 0 * z, z]), rgb=np.full((400, 3), 65535))
    show(window, wait, tmp_path / "pole.las")
    rows, columns = np.where(lit(window.walls[1].grab_pixels()))
    assert np.ptp(rows) > 300 and np.ptp(columns) < 40


def test_near_points_hide_far_points(window, wait, tmp_path):
    x, z = [a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 500), np.linspace(-1, 1, 500))]
    near, far = np.column_stack([x, 0 * x - .5, z]), np.column_stack([x, 0 * x + .5, z])
    rgb = np.zeros((len(x) * 2, 3))
    rgb[:len(x), 1] = rgb[len(x):, 0] = 65535
    write_las(tmp_path / "two.las", np.vstack([near, far]), rgb=rgb)
    show(window, wait, tmp_path / "two.las")
    middle = window.walls[1].grab_pixels()[300:500, 300:500].reshape(-1, 3).mean(0)
    assert middle[1] > 240 and middle[0] < 30


def test_flying_joins_walls_and_moves(window, wait, tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(200_000, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)  # stand inside a sphere
    write_las(tmp_path / "ball.las", xyz)
    show(window, wait, tmp_path / "ball.las")
    window.model_view_combo.setCurrentIndex(1)
    window.size_slider.setValue(300)
    pose(window, pitch=20)
    p = walls(window)
    assert lit(p[0]).mean() > 0.5
    band = lambda a: a.reshape(40, 20, -1, 3).mean((1, 2))
    assert abs(band(p[0][:, -20:]) - band(p[1][:, :20])).mean() < 25
    QTest.keyPress(window.walls[1], Qt.Key_W)
    wait(lambda: np.linalg.norm(window.state.camera.position) > 0.05)
    QTest.keyRelease(window.walls[1], Qt.Key_W)
    stopped = window.state.camera.position.copy()
    pause(100)
    np.testing.assert_allclose(window.state.camera.position, stopped)


def write_splats(path, xyz, scale, rgba, rot=(255, 128, 128, 128)):
    raw = np.zeros(len(xyz), loaders.SPLAT_DTYPE)
    raw["xyz"], raw["scale"], raw["rgba"], raw["rot"] = xyz, scale, rgba, rot
    path.write_bytes(raw.tobytes())


def test_splats_blend_from_back_to_front(window, wait, tmp_path):
    # File order is near first, so this only works if sorting does.
    xyz = [[0, 0, .5], [0, 0, -.5], [1, 0, 0], [-1, 0, 0]]
    rgba = [[0, 255, 0, 255], [255, 0, 0, 255], [0, 0, 255, 255], [0, 0, 255, 255]]
    write_splats(tmp_path / "a.splat", xyz, 0.1, rgba)
    show(window, wait, tmp_path / "a.splat")
    colour = centre(window.walls[1].grab_pixels())
    assert colour[1] > 240 and colour[0] < 15
    pose(window, yaw=180.0)
    wait(lambda: centre(window.walls[1].grab_pixels())[0] > 240)


def test_splats_keep_their_shape(window, wait, tmp_path):
    write_splats(tmp_path / "a.splat", [[0, 0, 0], [0, 0, 0]], [[.4, .1, .1]] * 2, [[255] * 4] * 2)
    show(window, wait, tmp_path / "a.splat")
    rows, columns = np.where(window.walls[1].grab_pixels()[..., 0] > 128)
    # Same position twice means no scaling: the eye is 1.5 away, 400 pixels = 1.5 units.
    assert np.ptp(columns) / np.ptp(rows) == pytest.approx(4, rel=0.1)


# ---------------------------------------------------------------- kiosk and playlist

def test_kiosk_works_at_once_and_esc_leaves(window, wait, position_map, monkeypatch):
    show(window, wait, position_map)
    front = window.walls[1]
    screen = QGuiApplication.primaryScreen()
    window.config["monitors"] = {front.windowTitle(): window._monitor_keys()[0]}
    window.kiosk_cb.setChecked(True)
    pause(300)
    assert front.windowFlags() & Qt.FramelessWindowHint
    assert front.geometry() == screen.geometry()
    assert centre(front.grab_pixels())[0] == pytest.approx(127, abs=4)  # still drawing
    QTest.keyClick(front, Qt.Key_Escape)
    pause(300)
    assert not window.kiosk_cb.isChecked()
    assert not front.windowFlags() & Qt.FramelessWindowHint
    assert centre(front.grab_pixels())[0] == pytest.approx(127, abs=4)


def test_playlist_advances_and_skips_bad_files(window, wait, position_map):
    for path in (position_map, "/gone.jpg", CLIP):
        window._add_to_playlist(path)
    window.config["playlist_seconds"] = 0.3
    window.playlist_cb.setChecked(True)
    wait(lambda: window.media_path == str(position_map))
    wait(lambda: window.media_path == str(CLIP))
    wait(lambda: window.media_path == str(position_map))  # the clip ended by itself


def test_playlist_of_only_bad_files_stops(window, wait):
    window._add_to_playlist("/gone.jpg")
    window.playlist_cb.setChecked(True)
    wait(lambda: not window.playlist_cb.isChecked())
    assert "None of the files" in window.info_lbl.text()
