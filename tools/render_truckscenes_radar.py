#!/usr/bin/env python3
"""Render MAN TruckScenes keyframes in the LiDAR range-image space.

Radar and LiDAR share ONE image space here: the ``LaserScan`` grid of
``networks/train/common/laserscan.py`` (see
``dataset/mantruckscenes/ts_image.py`` for the H/W/fov choice and why).  Radar
points from all six units are carried into the chosen LiDAR sensor frame with
the standard nuScenes pose chain, then binned with the identical projection
math, so a radar pixel and a LiDAR pixel are the same azimuth/elevation cell
and overlays line up pixel-for-pixel.

Per keyframe the tool writes::

    <scene>_<sample>_lidar.png            uint8 HxW   LiDAR range image
    <scene>_<sample>_radar_velocity.png   uint8 HxW   |velocity| dots on black
    <scene>_<sample>_radar_rcs.png        uint8 HxW   RCS dots on black
    <scene>_<sample>_overlay_velocity.png uint8 HxWx3 LiDAR bg + velocity dots
    <scene>_<sample>_overlay_rcs.png      uint8 HxWx3 LiDAR bg + RCS dots
    <scene>_<sample>_lidar.npy/.npy ...   the uint8 arrays as written
    <scene>_<sample>_arrays.npz           float LiDAR + radar channels and mask
    <scene>_<sample>_points.npz           only with --dump-points
    manifest.json                         grid, colors, per-frame registration

The dataset root comes from ``--root`` or ``TRUCKSCENES_ROOT``; nothing here
hardcodes a machine path.  Use the mini split (``--version v1.2-mini``) until
the trainval sensor archives are unpacked.

    nix develop -c bash -c "python3 tools/render_truckscenes_radar.py \
        --root /mnt/TruckScenes/man-truckscenes --out /tmp/ts_overlay \
        --frames 2 --zoom 1"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _path in (os.path.join(_REPO, "networks", "train"),
              os.path.join(_REPO, "networks", "train", "tasks", "semantic")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dataset.mantruckscenes import metadata as ts_meta
from dataset.mantruckscenes import ts_image as ts_image

# Radar dot colors, (R, G, B) at full value.  Chosen to sit far from the
# grayscale LiDAR background so a dot is never mistaken for a LiDAR return.
VELOCITY_COLOR = (0, 190, 255)
RCS_COLOR = (255, 120, 0)
#: A radar dot is one pixel, so it has to stay readable even when its value is
#: near the bottom of the normalization range: 0 m/s would otherwise paint a
#: black pixel over the grey LiDAR background and the dot would vanish.
#: Values above the floor still shade the tint, so magnitude stays visible.
OVERLAY_DOT_FLOOR = 0.55


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.environ.get("TRUCKSCENES_ROOT"),
                        help="dataset root holding v1.2-mini/ and samples/ "
                             "(default: $TRUCKSCENES_ROOT)")
    parser.add_argument("--version", default=ts_meta.DEFAULT_VERSION,
                        help="metadata table version (default %s)"
                             % ts_meta.DEFAULT_VERSION)
    parser.add_argument("--scene", action="append", default=None,
                        help="scene name, token, or a substring of the scene "
                             "description (e.g. 'clear'); repeatable. "
                             "Default: first scene")
    parser.add_argument("--frames", type=int, default=2,
                        help="keyframes per scene (0 = every keyframe); default 2")
    parser.add_argument("--out", default=os.path.join(tempfile.gettempdir(),
                                                      "truckscenes_radar"),
                        help="output directory (default: a temp dir)")
    parser.add_argument("--lidar-channel", default=ts_meta.LIDAR_CHANNELS[0],
                        help="LiDAR channel whose SENSOR FRAME is the image "
                             "space (default %s)" % ts_meta.LIDAR_CHANNELS[0])
    parser.add_argument("--lidar-channels", default=None,
                        help="comma-separated LiDAR channels merged into the "
                             "background image, nearest-range-wins "
                             "(default: all six; each unit covers a sector, so "
                             "one channel alone leaves most radar azimuths with "
                             "no LiDAR background)")
    parser.add_argument("--channels", default=None,
                        help="comma-separated radar channels (default: all six)")
    parser.add_argument("--H", type=int, default=ts_image.IMAGE_H, dest="H",
                        help="elevation bins (default %d)" % ts_image.IMAGE_H)
    parser.add_argument("--W", type=int, default=ts_image.IMAGE_W, dest="W",
                        help="azimuth bins (default %d)" % ts_image.IMAGE_W)
    parser.add_argument("--fov-up", type=float, default=ts_image.FOV_UP)
    parser.add_argument("--fov-down", type=float, default=ts_image.FOV_DOWN)
    parser.add_argument("--bg", choices=("range", "height", "remission"),
                        default="range",
                        help="LiDAR background channel (default range: near = "
                             "bright, darkening to --bg-max)")
    parser.add_argument("--bg-max", type=float, default=80.0,
                        help="range (m) that maps to black in the --bg range "
                             "background (default 80)")
    parser.add_argument("--vel-cap", type=float, default=30.0,
                        help="m/s mapped to full dot brightness")
    parser.add_argument("--rcs-min", type=float, default=-20.0,
                        help="dBsm mapped to zero dot brightness")
    parser.add_argument("--rcs-max", type=float, default=40.0,
                        help="dBsm mapped to full dot brightness")
    parser.add_argument("--zoom", type=int, default=1,
                        help="integer PNG upscale for eyeballing (default 1)")
    parser.add_argument("--dump-points", action="store_true",
                        help="also save the transformed reference-frame points")
    parser.add_argument("--list-scenes", action="store_true",
                        help="print the scenes in this version and exit")
    return parser.parse_args(argv)


def write_png(path: str, image: np.ndarray, zoom: int) -> bool:
    """Save a uint8 grayscale or RGB PNG; returns False when PIL is missing."""
    try:
        from PIL import Image
    except ImportError:
        return False
    if zoom > 1:
        image = np.repeat(np.repeat(image, zoom, axis=0), zoom, axis=1)
    mode = "RGB" if image.ndim == 3 else "L"
    Image.fromarray(image, mode=mode).save(path)
    return True


def normalize(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map ``values`` from [low, high] onto uint8 0..255."""
    span = float(high) - float(low)
    if span <= 0.0:
        raise ValueError("normalize(): high must exceed low")
    scaled = (np.asarray(values, dtype=np.float64) - float(low)) / span
    return np.clip(scaled, 0.0, 1.0)


def lidar_background(lidar: dict, args: argparse.Namespace) -> np.ndarray:
    """Grayscale uint8 LiDAR image; empty pixels stay black.

    Occupied pixels land in [40, 160] rather than 0..255: most TruckScenes
    returns are 5..30 m, so a plain ``1 - range/80`` ramp saturates the whole
    scene to white and the saturated radar dots would vanish into it.
    """
    if args.bg == "range":
        values = 1.0 - np.clip(lidar["range"] / float(args.bg_max), 0.0, 1.0)
    elif args.bg == "height":
        values = (lidar["xyz"][:, :, 2] + 5.0) / 40.0
    else:
        values = lidar["remission"]
    image = np.zeros(lidar["range"].shape, dtype=np.uint8)
    occupied = lidar["mask"] > 0
    image[occupied] = np.round(40.0 + 120.0 * normalize(values[occupied], 0.0, 1.0))
    return image


def paint(image: np.ndarray, values: np.ndarray, mask: np.ndarray,
          color: tuple, floor: float = 0.0) -> np.ndarray:
    """Draw normalized ``values`` (0..1) as ``color`` dots over an RGB image.

    ``values`` and ``mask`` are HxW (or 1-D with an HxWx3 ``image``).
    ``floor`` keeps a zero-valued dot (0 m/s, very low RCS) visible so "a radar
    return here" is never mistaken for "no return".
    """
    overlay = image.copy()
    tint = np.asarray(color, dtype=np.float64)
    rgb = np.round(tint * np.clip(np.asarray(values), floor, 1.0)[..., None])
    overlay[mask] = rgb[mask]
    return overlay


def pick_scenes(ts: ts_meta.TruckScenes, filters) -> list:
    scenes = ts.scene_records()
    if not filters:
        return scenes[:1]
    picked = []
    for pattern in filters:
        matches = [row for row in scenes
                   if pattern in row["name"]
                   or pattern == row["token"]
                   or pattern in row["description"]]
        if not matches:
            raise KeyError("no scene matches %r" % pattern)
        picked.extend(matches[:1])
    return picked


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.root:
        print("no dataset root: pass --root or set TRUCKSCENES_ROOT")
        return 2
    if not os.path.isdir(os.path.join(args.root, args.version)):
        print("no TruckScenes metadata at %s"
              % os.path.join(args.root, args.version))
        return 2

    ts = ts_meta.TruckScenes(args.root, version=args.version)
    if args.list_scenes:
        for scene in ts.scene_records():
            print("%-46s %2d samples  %s" % (scene["name"], scene["nbr_samples"],
                                             scene["description"]))
        return 0

    if args.lidar_channel not in ts_meta.LIDAR_CHANNELS:
        print("unknown --lidar-channel %r (known: %s)"
              % (args.lidar_channel, ", ".join(ts_meta.LIDAR_CHANNELS)))
        return 1
    lidar_channels = ([name.strip() for name in args.lidar_channels.split(",")
                       if name.strip()] if args.lidar_channels
                      else list(ts_meta.LIDAR_CHANNELS))
    if args.lidar_channel not in lidar_channels:
        lidar_channels.insert(0, args.lidar_channel)
    radar_channels = ([name.strip() for name in args.channels.split(",")
                       if name.strip()] if args.channels
                      else list(ts_meta.RADAR_CHANNELS))

    try:
        scenes = pick_scenes(ts, args.scene)
    except KeyError as exc:
        print(str(exc))
        return 1

    os.makedirs(args.out, exist_ok=True)
    entries = []
    png_ok = True
    grid = {"H": args.H, "W": args.W, "fov_up": args.fov_up,
            "fov_down": args.fov_down}
    for scene in scenes:
        samples = ts.keyframe_samples(scene["token"])
        if args.frames > 0:
            samples = samples[:args.frames]
        if not samples:
            print("scene %s has no keyframes" % scene["name"])
            continue
        for sample in samples:
            lidar = ts_image.lidar_images(ts, sample["token"], lidar_channels,
                                          args.lidar_channel, **grid)
            radar_records = ts.radar_records(sample["token"],
                                             channels=radar_channels,
                                             reference=args.lidar_channel)
            if not lidar["n_points"] or not radar_records:
                print("sample %s has no LiDAR/radar keyframe files"
                      % sample["token"])
                continue
            points = ts_image.radar_points(radar_records)
            radar = ts_image.radar_image(points, **grid)
            registration = ts_image.registration_stats(
                lidar["mask"], lidar["range"], points, **grid)

            stem = "%s_%s" % (scene["name"], sample["token"][:12])
            names = []
            bg = lidar_background(lidar, args)

            speed_u8 = np.round(normalize(radar["velocity"], 0.0, args.vel_cap)
                                * 255.0).astype(np.uint8)
            rcs_u8 = np.round(normalize(radar["rcs"], args.rcs_min, args.rcs_max)
                              * 255.0).astype(np.uint8)
            radar_mask = radar["mask"] > 0
            assert speed_u8.shape == rcs_u8.shape == bg.shape

            def emit(name, image, mode, array=None):
                """Write the PNG and the numeric companion.

                The ``.npy`` is always the single-channel measurement map
                (0..255 of the normalized value, or the LiDAR background),
                never the RGB composite: the colors are presentation, the
                numbers are the data.
                """
                path = os.path.join(args.out, "%s_%s.png" % (stem, name))
                if write_png(path, image, max(1, args.zoom)):
                    names.append(os.path.basename(path))
                else:
                    png_ok = False
                np.save(os.path.join(args.out, "%s_%s.npy" % (stem, name)),
                        image if array is None else array)
                names.append(os.path.basename(path).replace(".png", ".npy"))
                return mode

            emit("lidar", bg, "L")
            # Radar-only views keep the dot colors so the two channels stay
            # comparable with the overlays.
            blank = np.zeros((radar["velocity"].shape[0],
                              radar["velocity"].shape[1], 3), dtype=np.uint8)
            emit("radar_velocity", paint(blank, normalize(radar["velocity"], 0.0,
                                                          args.vel_cap),
                                         radar_mask, VELOCITY_COLOR, floor=0.25),
                 "RGB", array=speed_u8)
            emit("radar_rcs", paint(blank, normalize(radar["rcs"], args.rcs_min,
                                                     args.rcs_max),
                                    radar_mask, RCS_COLOR, floor=0.25),
                 "RGB", array=rcs_u8)
            emit("overlay_velocity", paint(np.dstack([bg, bg, bg]),
                                           normalize(radar["velocity"], 0.0,
                                                     args.vel_cap),
                                           radar_mask, VELOCITY_COLOR,
                                           floor=OVERLAY_DOT_FLOOR),
                 "RGB", array=speed_u8)
            emit("overlay_rcs", paint(np.dstack([bg, bg, bg]),
                                      normalize(radar["rcs"], args.rcs_min,
                                                args.rcs_max),
                                      radar_mask, RCS_COLOR,
                                      floor=OVERLAY_DOT_FLOOR),
                 "RGB", array=rcs_u8)

            arrays = os.path.join(args.out, "%s_arrays.npz" % stem)
            np.savez_compressed(
                arrays,
                lidar_range=lidar["range"], lidar_remission=lidar["remission"],
                lidar_xyz=lidar["xyz"], lidar_mask=lidar["mask"],
                radar_velocity=radar["velocity"], radar_rcs=radar["rcs"],
                radar_mask=radar["mask"], radar_row=radar["row"],
                radar_col=radar["col"], radar_depth=radar["depth"],
                **{key: np.float64(value) for key, value in grid.items()})
            names.append(os.path.basename(arrays))

            if args.dump_points:
                path = os.path.join(args.out, "%s_points.npz" % stem)
                np.savez_compressed(path, xyz=points["xyz"],
                                    velocity=points["velocity"],
                                    speed=points["speed"], rcs=points["rcs"],
                                    channels=np.array(points["channels"]))
                names.append(os.path.basename(path))

            entries.append({
                "scene": scene["name"],
                "scene_token": scene["token"],
                "weather": scene["weather"],
                "time_of_day": scene["time_of_day"],
                "description": scene["description"],
                "sample_token": sample["token"],
                "timestamp_us": sample.get("timestamp"),
                "shape": list(lidar["range"].shape),
                "reference_frame": args.lidar_channel,
                "lidar_channels": lidar_channels,
                "radar_channels": radar_channels,
                "lidar_points": lidar["n_points"],
                "lidar_pixels": lidar["n_pixels"],
                "radar_points": radar["n_points"],
                "radar_pixels": radar["n_pixels"],
                "radar_in_fov": radar["n_in_fov"],
                "registration": registration,
                "files": names,
            })
            print("%-46s %s  lidar %6d pts/%6d px  radar %5d pts/%5d px  "
                  "static-in-lidar %.0f%%"
                  % (scene["name"], sample["token"][:12], lidar["n_points"],
                     lidar["n_pixels"], radar["n_points"], radar["n_pixels"],
                     100.0 * registration["occupied_static"]))

    manifest = os.path.join(args.out, "manifest.json")
    with open(manifest, "w") as fh:
        json.dump({
            "root": ts.dataroot,
            "version": ts.version,
            "image_space": {
                "source": "common.laserscan.LaserScan (project=True)",
                **grid,
                "degrees_per_column": 360.0 / args.W,
                "degrees_per_row": (args.fov_up + abs(args.fov_down)) / args.H,
                "pixel_merge": "nearest range wins",
            },
            "background": {"channel": args.bg, "near_is_bright": args.bg == "range",
                           "range_max_m": args.bg_max},
            "radar_colors": {"velocity": list(VELOCITY_COLOR),
                             "rcs": list(RCS_COLOR)},
            "radar_normalization": {"velocity_mps": [0.0, args.vel_cap],
                                    "rcs_dbsm": [args.rcs_min, args.rcs_max]},
            "frames": entries,
        }, fh, indent=2)
        fh.write("\n")

    print("wrote %d frame(s) to %s (%s)" % (len(entries), args.out,
                                            os.path.basename(manifest)))
    if not png_ok:
        print("warning: PIL is unavailable, only .npy/.npz were written")
    return 0 if entries else 1


if __name__ == "__main__":
    sys.exit(main())
