#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Render the figures used in the docs, from real nuScenes keyframes.

Why this exists
---------------
The README describes what the network sees, what the synthetic snowfall does to
it, and how the radar layers line up.  Those are all claims about data, and a
picture of the actual tensors is worth more than a paragraph describing them --
but the figures must be reproducible from the dataset rather than pasted-in
binaries nobody can check.

Every panel is produced through the SAME code the training parser uses
(`LaserScan` for the lidar projection, `dataset/nuscenes/sidecar.py` for the
augmented cloud, `dataset/nuscenes/radar.py` for the transform and projection),
so a figure that looks wrong is a real pipeline bug rather than a rendering one.

Usage
-----
  python3 tools/render_docs_images.py \\
      --root /path/to/nuScenes \\
      --out docs/images \\
      --scenes scene-0001,scene-0003 \\
      --snowfall-dir /path/to/snowfall

The snowfall panel is skipped (with a notice) when no sidecar exists for the
chosen keyframe, so this runs on a bare download too.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (os.path.join(_REPO, "networks", "train"),
           os.path.join(_REPO, "networks", "train", "tasks", "semantic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def load_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle)


def colour_lut(color_map):
    """raw id -> (r, g, b) in 0..1, sized to the largest key."""
    maxkey = max(int(k) for k in color_map)
    lut = np.zeros((maxkey + 1, 3), dtype=np.float64)
    for key, rgb in color_map.items():
        lut[int(key)] = np.asarray(rgb, dtype=np.float64) / 255.0
    return lut


def read_scan(path, feature_dim=5):
    return np.fromfile(path, dtype=np.float32).reshape((-1, feature_dim))


def make_scan(points, sensor):
    """Project a cloud exactly as training does (the real `LaserScan`)."""
    from common.laserscan import LaserScan

    scan = LaserScan(project=True, H=sensor["H"], W=sensor["W"],
                     fov_up=sensor["fov_up"], fov_down=sensor["fov_down"],
                     feature_dim=5, use_channels=4)
    scan.set_points(points[:, :3].astype(np.float32),
                    points[:, 3].astype(np.float32))
    return scan


def keyframe(root, version, scene, index=0):
    """(sample_token, scan_path, label_path) for one keyframe of a scene."""
    from common.dataset_paths import build_index
    entries = build_index(root, version, [scene], gt=True).get(scene, [])
    if not entries:
        raise SystemExit("scene {} has no keyframes in {}".format(scene, version))
    entry = entries[min(index, len(entries) - 1)]
    return entry[1], entry[2], entry[3]


# ------------------------------------------------------------------ figures
def figure_lidar_input(out_path, root, version, scene, sensor, config, index=0):
    """What the network is fed: range image, intensity, and the class layout."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    token, scan_path, label_path = keyframe(root, version, scene, index)
    raw = read_scan(scan_path)
    scan = make_scan(raw, sensor)
    labels = np.fromfile(label_path, dtype=np.uint8)
    lut = colour_lut(config["color_map"])

    proj_range = np.asarray(scan.proj_range, dtype=np.float32)
    proj_int = np.asarray(scan.proj_remission, dtype=np.float32)
    mask = np.asarray(scan.proj_mask, dtype=np.float32) > 0
    occupied = mask

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))

    ax = axes[0]
    im = ax.imshow(np.where(occupied, proj_range, np.nan), cmap="viridis",
                   aspect="auto")
    ax.set_title("range image (m)  --  32 x 1024, HDL-32E")
    plt.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[1]
    im = ax.imshow(np.where(occupied, proj_int, np.nan), cmap="magma",
                   aspect="auto")
    ax.set_title("return intensity")
    plt.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[2]
    ax.set_title("top-down, coloured by lidarseg class")
    present = np.unique(labels)
    for raw_id in present:
        sel = labels == raw_id
        name = config["labels"].get(int(raw_id), str(raw_id))
        ax.scatter(raw[:, 0][sel], raw[:, 1][sel], s=0.15,
                   color=lut[raw_id] if raw_id < len(lut) else (0.5, 0.5, 0.5),
                   label="{} ({})".format(int(raw_id), name), linewidths=0)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", markerscale=8, fontsize=6, framealpha=0.85)

    fig.suptitle("{} / {}   ({} points, {} labelled classes)".format(
        scene, token[:8], len(raw), len(present)), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return {"scene": scene, "sample_token": token, "points": int(len(raw)),
            "classes": [int(c) for c in present], "figure": out_path}


def figure_snowfall(out_path, root, version, scene, sensor, config,
                    snowfall_dir, index=0, seed_row=None):
    """Clean vs snow-augmented, from the sidecar the trainer actually reads."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dataset.nuscenes import sidecar

    token, scan_path, _label_path = keyframe(root, version, scene, index)
    raw = read_scan(scan_path)
    sc_path, _lbl_path = sidecar.mirror_paths(snowfall_dir, scene, token)
    if not os.path.isfile(sc_path):
        return None
    augmented, labels_out = sidecar.reconstruct(raw, sidecar_file=sc_path)

    # The simulator's channel column is overwritten with its own annotation:
    # 0 unaffected, 1 attenuated (intensity only), 2 replaced (position scaled).
    label = augmented[:, 4].astype(np.int64)
    snow = label > 0
    n_att = int((label == 1).sum())
    n_rep = int((label == 2).sum())

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    ax = axes[0]
    ax.set_title("real keyframe  ({} points)".format(len(raw)))
    ax.scatter(raw[:, 0], raw[:, 1], s=0.15, c="0.6", linewidths=0)
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax = axes[1]
    ax.set_title("+ simulated snowfall  ({} points, {:.1%} snow)".format(
        len(augmented), snow.mean()))
    ax.scatter(augmented[~snow, 0], augmented[~snow, 1], s=0.15, c="0.6",
               linewidths=0, label="unaffected")
    ax.scatter(augmented[label == 1, 0], augmented[label == 1, 1], s=1.2,
               c="tab:cyan", linewidths=0, label="attenuated ({})".format(n_att))
    ax.scatter(augmented[label == 2, 0], augmented[label == 2, 1], s=2.5,
               c="tab:red", linewidths=0, label="replaced ({})".format(n_rep))
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.legend(loc="upper right", markerscale=4, fontsize=7, framealpha=0.85)

    ax = axes[2]
    ax.set_title("labelled class mix written to the sidecar")
    snow_labels = np.fromfile(sc_path.replace(".snow.npz",
                                              ".snow.labels.bin"), dtype=np.uint8)
    ids, counts = np.unique(snow_labels, return_counts=True)
    names = [config["labels"].get(int(i), str(int(i))) for i in ids]
    order = np.argsort(-counts)
    ax.barh([names[i] for i in order][::-1],
            [counts[i] for i in order][::-1], color="tab:blue")
    ax.set_xlabel("points")
    ax.tick_params(axis="y", labelsize=7)
    n_snow = int((snow_labels == config["files"].get("snowfall_raw_id", 32)).sum())
    ax.set_title("raw 32 = synthetic snow: {} points ({:.1%})".format(
        n_snow, n_snow / max(len(snow_labels), 1)), fontsize=10)

    fig.suptitle("Simulated snowfall on real geometry  --  {} / {}".format(
        scene, token[:8]), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return {"scene": scene, "sample_token": token,
            "points_before": int(len(raw)), "points_after": int(len(augmented)),
            "attenuated": n_att, "replaced": n_rep,
            "snow_points": n_snow, "figure": out_path}


def figure_montage(out_path, root, version, scenes, sensor, index=0):
    """A grid of range images, one per scene, to show what the corpus looks like.

    The point of this panel is breadth rather than detail: it is the quickest
    way to notice that an entire scene type is being projected wrong (a bad
    fov, a flipped axis, a scene whose keyframes are mostly empty).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(scenes)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.1 * nrows),
                             squeeze=False)
    for i, scene in enumerate(scenes):
        ax = axes[i // ncols][i % ncols]
        try:
            token, scan_path, _label_path = keyframe(root, version, scene, index)
            raw = read_scan(scan_path)
            scan = make_scan(raw, sensor)
            occ = np.asarray(scan.proj_mask, dtype=np.float32) > 0
            img = np.where(occ, np.asarray(scan.proj_range, np.float32), np.nan)
            im = ax.imshow(img, cmap="viridis", aspect="auto", vmin=0, vmax=60)
            ax.set_title("{}  ({} pts)".format(scene, len(raw)), fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.025)
        except Exception as exc:  # a scene can be missing from a partial tree
            ax.text(0.5, 0.5, "{}\n{}".format(scene, exc), ha="center",
                    va="center", fontsize=7, wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
        if i % ncols == 0:
            ax.set_ylabel("ring")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("range images across scenes  --  {} / keyframe {}".format(
        version, index), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return {"scenes": scenes, "figure": out_path}


def figure_radar(out_path, root, version, scene, sensor, channels, index=0):
    """The 4-panel radar registration figure, single frame, doc-sized."""
    sys.path.insert(0, _HERE)
    import render_radar_overlay as rro

    token, scan_path, _label_path = keyframe(root, version, scene, index)
    raw = read_scan(scan_path)
    scan = make_scan(raw, sensor)
    rcs, vel, details = rro.radar_images(root, version, scene, token, sensor,
                                        channels)
    if not details:
        return None

    # Reuse the tool's renderer into a temp name, then rename to the doc name.
    tmp_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    tag = "{}_{}".format(scene, token)
    stats = rro.render_one(tmp_dir, tag, scan, rcs, vel, details, sensor)
    produced = stats["figure"]
    if os.path.abspath(produced) != os.path.abspath(out_path):
        os.replace(produced, out_path)
    stats["figure"] = out_path
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--root", required=True,
                    help="nuScenes root (contains v1.0-*/ and samples/)")
    ap.add_argument("--out", default=os.path.join(_REPO, "docs", "images"),
                    help="output directory for the PNGs")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scenes", default="scene-0001,scene-0003",
                    help="comma-separated scenes; the first is used for the "
                         "single-frame panels")
    ap.add_argument("--index", type=int, default=0,
                    help="which keyframe of the scene (0 = first)")
    ap.add_argument("--snowfall-dir", default=None,
                    help="converter output root; the snowfall panel needs it")
    ap.add_argument("--data-config", default=os.path.join(
        _REPO, "config", "labels", "nuscenes-lidarseg.yaml"))
    ap.add_argument("-a", "--config", default=os.path.join(
        _REPO, "networks", "fourdenoisenet.yml"))
    args = ap.parse_args(argv)

    config = load_yaml(args.data_config)
    arch = load_yaml(args.config)
    sensor_cfg = arch.get("dataset", {}).get("sensor", {})
    sensor = {
        "H": int(sensor_cfg.get("img_prop", {}).get("height", 32)),
        "W": int(sensor_cfg.get("img_prop", {}).get("width", 1024)),
        "fov_up": float(sensor_cfg.get("fov_up", 10.67)),
        "fov_down": float(sensor_cfg.get("fov_down", -30.67)),
    }
    channels = sensor_cfg.get("radar_channels", ["RADAR_FRONT"])
    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]

    os.makedirs(args.out, exist_ok=True)
    written = []

    def report(name, path, info):
        written.append(path)
        print("  {:<28} {}".format(name, os.path.relpath(path, _REPO)))
        if info:
            for key in sorted(info):
                if key != "figure":
                    print("      {}: {}".format(key, info[key]))

    print("rendering docs figures into {}".format(os.path.relpath(args.out, _REPO)))
    path = os.path.join(args.out, "lidar_input.png")
    report("lidar input", path,
           figure_lidar_input(path, args.root, args.version, scenes[0], sensor,
                              config, args.index))

    if args.snowfall_dir:
        path = os.path.join(args.out, "snowfall_injection.png")
        info = figure_snowfall(path, args.root, args.version, scenes[0], sensor,
                               config, args.snowfall_dir, args.index)
        if info is None:
            print("  snowfall_injection.png      SKIPPED (no sidecar for "
                  "{} keyframe {})".format(scenes[0], args.index))
        else:
            report("snowfall injection", path, info)
    else:
        print("  snowfall_injection.png      SKIPPED (no --snowfall-dir)")

    path = os.path.join(args.out, "scene_montage.png")
    multi = scenes if len(scenes) > 1 else [scenes[0]]
    report("scene montage", path,
           figure_montage(path, args.root, args.version, multi, sensor,
                          args.index))

    path = os.path.join(args.out, "radar_overlay.png")
    info = figure_radar(path, args.root, args.version, scenes[0], sensor,
                        channels, args.index)
    if info is None:
        print("  radar_overlay.png           SKIPPED (no radar channel)")
    else:
        info.pop("channels", None)
        report("radar overlay", path, info)

    print("\n{} figure(s) written".format(len(written)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
