import laspy
import numpy as np
import pytest
from PIL import Image
from plyfile import PlyData, PlyElement

from triptych import loaders


def write_las(path, xyz, rgb=None, intensity=None):
    header = laspy.LasHeader(point_format=0 if rgb is None else 3, version="1.2")
    header.scales, header.offsets = [0.001] * 3, np.min(xyz, axis=0)
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.asarray(xyz, dtype=float).T
    if rgb is not None:
        las.red, las.green, las.blue = np.asarray(rgb, dtype="u2").T
    if intensity is not None:
        las.intensity = intensity
    las.write(path)


def write_ply(path, **columns):
    data = np.empty(len(columns["x"]), dtype=[(k, np.asarray(v).dtype.str) for k, v in columns.items()])
    for key, value in columns.items():
        data[key] = value
    PlyData([PlyElement.describe(data, "vertex")]).write(path)


def test_las_keeps_detail_in_map_coordinates(tmp_path):
    xyz = np.random.default_rng(0).random((5000, 3)) * 10 + [427000.0, 542000.0, 80.0]
    write_las(tmp_path / "a.las", xyz)
    cloud = loaders.load(tmp_path / "a.las")
    expected, _ = loaders.normalise(xyz)
    np.testing.assert_allclose(cloud.positions, expected, atol=2e-4)
    assert cloud.rgb is None and cloud.intensity is None and cloud.up_axis == "z"


def test_laz_reads(tmp_path):
    write_las(tmp_path / "a.laz", np.random.default_rng(0).random((50, 3)), rgb=np.full((50, 3), 65535))
    assert (loaders.load(tmp_path / "a.laz").rgb == 255).all()


def test_las_thins_evenly_across_chunks(tmp_path):
    write_las(tmp_path / "a.las", np.random.default_rng(0).random((1001, 3)))
    cloud = loaders.load_las(tmp_path / "a.las", max_points=100)
    assert cloud.total == 1001 and 85 <= len(cloud.positions) <= 100


def test_empty_colour_falls_back_to_height(tmp_path):
    xyz = np.column_stack([np.zeros(100), np.zeros(100), np.arange(100.0)])
    write_las(tmp_path / "a.las", xyz, rgb=np.zeros((100, 3)))
    cloud = loaders.load(tmp_path / "a.las")
    assert cloud.rgb is None
    brightness = loaders.colour_points(cloud).sum(1).astype(int)
    assert brightness[-1] > brightness[0] + 200


def test_intensity_colours(tmp_path):
    write_las(tmp_path / "a.las", np.random.default_rng(0).random((100, 3)), intensity=np.arange(100))
    colours = loaders.colour_points(loaders.load(tmp_path / "a.las"), "intensity")
    assert (colours[:, 0] == colours[:, 2]).all() and colours[-1, 0] > colours[0, 0]


def test_stray_points_do_not_shrink_the_scene():
    xyz = np.random.default_rng(0).random((5000, 3))
    xyz[0] = 1e6
    points, _ = loaders.normalise(xyz)
    assert np.linalg.norm(points[1:], axis=1).max() > 0.9


def test_plain_ply_is_a_point_cloud(tmp_path):
    n = 20
    write_ply(tmp_path / "a.ply", x=np.arange(n, dtype="f4"), y=np.zeros(n, "f4"), z=np.zeros(n, "f4"),
              red=np.full(n, 100, "u1"), green=np.zeros(n, "u1"), blue=np.zeros(n, "u1"))
    cloud = loaders.load(tmp_path / "a.ply")
    assert isinstance(cloud, loaders.PointCloud) and cloud.rgb[0].tolist() == [100, 0, 0]


def test_splat_ply(tmp_path):
    n = 8
    one = np.ones(n, "f4")
    write_ply(tmp_path / "a.ply", x=np.arange(n, dtype="f4"), y=0 * one, z=0 * one,
              f_dc_0=one, f_dc_1=0 * one, f_dc_2=-one, opacity=0 * one,
              scale_0=one * np.log(0.5).astype("f4"), scale_1=-3 * one, scale_2=-3 * one,
              rot_0=one, rot_1=0 * one, rot_2=0 * one, rot_3=0 * one)
    splats = loaders.load(tmp_path / "a.ply")
    assert isinstance(splats, loaders.Splats)
    np.testing.assert_allclose(splats.rgba[0], [199, 127, 55, 127], atol=1)
    # Size is scaled with the scene: neighbours were 1 apart and splats 0.5 wide.
    gap = splats.positions[1, 0] - splats.positions[0, 0]
    assert np.sqrt(splats.covariance[0, 0]) == pytest.approx(gap / 2, rel=1e-4)


def test_covariance_rotates():
    s = np.sqrt(0.5)
    turned = loaders.covariance(np.array([[3.0, 1, 1]], "f4"), np.array([[s, 0, 0, s]], "f4"))  # 90° about z
    np.testing.assert_allclose(turned, [[1, 0, 0, 9, 0, 1]], atol=1e-5)


def test_splat_binary(tmp_path):
    raw = np.zeros(4, loaders.SPLAT_DTYPE)
    raw["xyz"][:, 0], raw["scale"], raw["rgba"], raw["rot"] = range(4), 0.1, [10, 20, 30, 255], [255, 128, 128, 128]
    (tmp_path / "a.splat").write_bytes(raw.tobytes())
    splats = loaders.load(tmp_path / "a.splat")
    assert len(splats.positions) == 4 and splats.rgba[0].tolist() == [10, 20, 30, 255]


@pytest.mark.parametrize("name,data", [("a.splat", b""), ("a.splat", b"123"), ("a.las", b"nope"), ("a.ply", b"nope"),
                                       ("a.jpg", b"nope"), ("a.txt", b"")])
def test_bad_files_raise(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(Exception):
        loaders.load(tmp_path / name)


def test_large_image_is_reduced(tmp_path):
    Image.new("RGB", (400, 200)).save(tmp_path / "a.png")
    assert loaders.load_image(tmp_path / "a.png", 100).pixels.shape == (50, 100, 3)
