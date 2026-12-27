<div align="center">
  <img src="banner.svg" alt="Triptych360 Banner" width="800"/>
</div>

# Triptych360 - 360 Media + 3D Video Wall Controller

Triptych360 shows 360° photos, 360° videos and 3D scans across two or three walls.

One control window drives everything. Each wall is its own window, and can fill its own monitor or projector.

## Features

- **Walls that join**: the picture runs from wall to wall at any tilt and any zoom.
- **360 video with sound**: play, pause, seek and loop. Hardware decoding is used where available.
- **3D data**: LiDAR point clouds and Gaussian splats. View them from outside, or fly inside.
- **Kiosk Mode**: fills your monitors straight away. You choose which wall goes where.
- **Playlist**: shows a list of files in turn, for exhibitions.
- **SpaceMouse support**: look around, and fly, with a 3Dconnexion SpaceMouse.
- **Auto-rotate**: the view turns slowly after 5 seconds without input.
- **Remembers your setup**: media, view, walls, monitors and playlist return on the next launch.

## Setup

You need **Python 3.12 or newer** and a graphics card with **OpenGL 3.3**. On a Mac, you need **macOS 14 or newer**.

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Only for a SpaceMouse on a Mac:
   ```bash
   brew install hidapi
   ```

## Start

```bash
python triptych360.py
```

Click **Load Media / 3D Model**. Try `sample_equirectangular.jpg` or `example360Photo.JPG` first.

## File types

| Kind | Types |
| --- | --- |
| Images | `.png` `.jpg` `.jpeg` |
| Videos | `.mp4` `.mkv` `.avi` `.mov` |
| LiDAR point clouds | `.las` `.laz` |
| Gaussian splats | `.ply` `.splat` |
| Other point clouds | `.ply` |

## Controls

These work in the control window and in every wall window.

| Action | Control |
| --- | --- |
| Look around | Drag the mouse, or arrow keys |
| Zoom | Scroll, or `+` and `-` |
| Reset the view | `R` |
| Play or pause | `Space` |
| Next or previous in the playlist | `Page Down` / `Page Up` |
| Fly (3D data, **Fly inside**) | `W` `A` `S` `D`, `Q` down, `E` up, `Shift` faster |
| Leave Kiosk Mode | `Esc` |

## Walls

**Left and right use stage directions.** They are named for someone standing on stage and facing the audience.

- **Stage Left** is on the **audience's right**. It shows the right side of the photo.
- **Stage Right** is on the **audience's left**. It shows the left side of the photo.
- With two screens, you get Front and Stage Right.

**Settings on the Walls tab:**

- **Angle between walls**: how far you turn from one wall to face the next. Use 90° for a square room.
- **Keep walls joined when zooming**: leave this on for a continuous picture. The view is true to life when the zoom equals the wall angle. Press `R` to return to it.
- **Picture shape**: 1:1 and 16:9 add black bars instead of stretching the picture.

## Kiosk Mode

1. Click **Identify Monitors** to see each monitor's number.
2. Choose a monitor for each wall, or leave it on **Automatic**.
3. Tick **Kiosk Mode**.

Automatic keeps the control window's monitor free when there is one to spare. Press `Esc` to leave.

## 3D data

- **View**: *Around the model* shows a different side on each wall. *Fly inside* surrounds you with the scan.
- **Point colour**: use the file's own colours, height or intensity. Files without colour use height.
- **Which way is up**: change this if the model lies on its side or is upside down.
- Very large files are thinned to 10 million points or 5 million splats. The control window tells you when this happens.

## Playlist

Images and 3D data stay up for the time you set. Videos play once, all the way through. Files that cannot be opened are skipped.

If **Play the list** is ticked when you close the app, the playlist starts by itself next time.

## Saved settings

Settings are kept in your own user folder, not in this one:

- **Mac**: `~/Library/Application Support/Triptych360/config.json`
- **Windows**: `%APPDATA%\Triptych360\config.json`
- **Linux**: `~/.local/share/Triptych360/config.json`

If you have a `config.json` here from an older version, it is read once and carried over.

## For developers

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests open real windows, so they need a display. On a Linux server, use `xvfb-run python -m pytest`.

| File | Job |
| --- | --- |
| `triptych/camera.py` | Wall and camera geometry |
| `triptych/loaders.py` | Reads images, LiDAR and splats |
| `triptych/gpu.py` | One shared copy of the scene for all walls |
| `triptych/shaders.py` | Drawing code for the graphics card |
| `triptych/viewer.py` | One wall window |
| `triptych/video.py` | Video and sound |
| `triptych/controller.py` | The control window |
| `triptych/monitors.py` | Matches walls to monitors |
| `triptych/settings.py` | Loads and saves settings |

`python create_sample.py` makes a new test grid. `python tools/check_spacemouse.py` prints live SpaceMouse values.
