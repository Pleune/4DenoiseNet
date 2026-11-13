#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Render the lidar and radar inputs as overlays, to verify the data pipeline.

Why this exists
---------------
Two of the most likely ways to get radar fusion silently wrong produce output
that still trains:

* the radar points are in the RADAR sensor frame rather than the LIDAR frame, so
  the two images are offset by the sensor's mounting position; and
* the range-image projection used for radar does not match the one `LaserScan`
  uses for lidar, so the two images are offset by a row or a column.

Neither raises an exception and neither makes the loss obviously wrong -- the
network just cannot exploit the radar channels.  This tool renders the layers
that must line up, so the mismatch is visible, and prints the registration
statistics that make it measurable.

It reuses the TRAINING parser (`dataset/nuscenes/parser.py`) to produce the
radar images, so what it renders is what training sees, not a reimplementation.

Usage
-----
  python tools/render_radar_overlay.py \\
      --root "$NUSCENES" --scene scene-0001 --frames 3 \\
      --config networks/fourdenoisenet.yml \\
      --data-config config/labels/nuscenes-lidarseg.yaml \\
      --out /tmp/radar_overlay

Every figure is written as a PNG into `--out`; a text summary is written to
`--out/registration.txt` and echoed to stdout.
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


def _load_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle)


def _radar_source():
    from dataset.nuscenes import radar
    return radar


def make_scan(scan_path, sensor):
    """Open one lidar keyframe and project it, exactly as training does.

    Uses the TRAINING projection (`LaserScan`), not a copy of it, so whatever
    this tool renders is what the parser feeds the network.
    """
    from common.laserscan import LaserScan

    scan = LaserScan(project=True, H=sensor["H"], W=sensor["W"],
                     fov_up=sensor["fov_up"], fov_down=sensor["fov_down"],
                     feature_dim=5, use_channels=4)
    raw = np.fromfile(scan_path, dtype=np.float32).reshape((-1, 5))
    scan.set_points(raw[:, :3].astype(np.float32),
                    raw[:, 3].astype(np.float32))
    return scan


def radar_images(root, version, scene, sample_token, sensor, channels):
    """Produce the two radar images for one keyframe via the real metadata."""
    radar = _radar_source()
    from common.dataset_paths import load_json

    ver_dir = os.path.join(root, version)
    sample_data = load_json(os.path.join(ver_dir, "sample_data.json"))
    calib_tbl = load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
    sensor_tbl = load_json(os.path.join(ver_dir, "sensor.json"))
    calib = {c["token"]: c for c in calib_tbl}
    pose = {p["token"]: p for p in load_json(os.path.join(ver_dir,
                                                         "ego_pose.json"))}
    # `sample_data` records on the real download have no `channel`; resolve it
    # through calibrated_sensor -> sensor, exactly as the parser does.
    channel_by_calib = radar.channel_by_calibrated_sensor(calib_tbl,
                                                          sensor_tbl)
    lidar_sd = None
    for sd in sample_data:
        if (sd.get("sample_token") == sample_token and sd.get("is_key_frame")
                and radar.channel_of_record(sd, calib,
                                            channel_by_calib) == "LIDAR_TOP"):
            lidar_sd = sd
            break
    if lidar_sd is None:
        raise SystemExit("no LIDAR_TOP keyframe for sample {}".format(sample_token))

    H = sensor["H"]
    W = sensor["W"]
    rcs_images, vel_images = [], []
    details = []
    for channel in channels:
        hits = radar.find_radar_files(sample_data, sample_token, channel,
                                      channel_by_calib)
        if not hits:
            continue
        sd = hits[0]
        T = radar.radar_to_lidar_matrix(
            calib[sd["calibrated_sensor_token"]], pose[sd["ego_pose_token"]],
            calib[lidar_sd["calibrated_sensor_token"]],
            pose[lidar_sd["ego_pose_token"]])
        path = os.path.join(root, sd["filename"])
        raw = radar.read_radar_file(path, filters=False)
        filt = radar.filter_points(raw)
        xyz = radar.apply_transform(
            filt[[radar.COL_X, radar.COL_Y, radar.COL_Z], :].T, T)
        vel_xy = filt[[radar.COL_VX_COMP, radar.COL_VY_COMP], :].T
        vel3 = np.zeros((vel_xy.shape[0], 3))
        vel3[:, :2] = vel_xy
        vel3 = radar.rotate_vectors(vel3, T)
        merged = filt.copy()
        merged[[radar.COL_X, radar.COL_Y, radar.COL_Z], :] = xyz.T
        merged[[radar.COL_VX_COMP, radar.COL_VY_COMP], :] = vel3[:, :2].T
        rcs, vel, mask = radar.project_radar(merged, H, W, sensor["fov_up"],
                                             sensor["fov_down"])
        rcs_images.append(rcs)
        vel_images.append(vel)
        details.append({
            "channel": channel,
            "path": path,
            "n_raw": raw.shape[1],
            "n_filtered": filt.shape[1],
            "n_cells": int(mask.sum()),
            "xyz": xyz,
            # Untransformed positions, kept so the registration check can
            # compare against a no-op baseline instead of a magic threshold.
            "xyz_raw": filt[[radar.COL_X, radar.COL_Y, radar.COL_Z], :].T.copy(),
            "rcs_values": filt[radar.COL_RCS, :],
            "velocity": vel3[:, :2],
            "T": T,
        })

    if not rcs_images:
        zeros = np.zeros((H, W), dtype=np.float32)
        return zeros, zeros, details
    rcs = np.maximum.reduce(rcs_images)
    stacked = np.stack(vel_images)
    occupied = stacked != 0.0
    counts = occupied.sum(axis=0)
    vel = np.where(counts > 0, stacked.sum(axis=0) / np.maximum(counts, 1), 0.0)
    return rcs.astype(np.float32), vel.astype(np.float32), details


def keyframes_for_scene(root, version, scene):
    """[(timestamp, sample_token, scan_path)] for one scene, in time order."""
    from common.dataset_paths import build_index
    by_scene = build_index(root, version, [scene], gt=True)
    return [(t, tok, scan) for (t, tok, scan, _lab) in by_scene.get(scene, [])]


def render_one(out_dir, tag, scan, rcs, vel, details, sensor):
    """Write the four figures for one keyframe; return a stats dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = sensor["H"], sensor["W"]
    lidar_range = np.asarray(scan.proj_range, dtype=np.float32)
    lidar_int = np.asarray(scan.proj_remission, dtype=np.float32)
    mask = np.asarray(scan.proj_mask, dtype=np.float32)
    lidar_occ = mask > 0

    radar_occ = rcs != 0.0
    n_radar = int(radar_occ.sum())
    # Registration check: how many occupied radar cells also hold a lidar
    # return.  A correct transform chain puts them on top of each other; a
    # frame mismatch (e.g. forgetting radar_to_lidar) makes the overlap collapse
    # toward the chance rate.
    both = int((radar_occ & lidar_occ).sum())
    chance = (n_radar * int(lidar_occ.sum())) / float(max(H * W, 1))
    overlap = both / float(max(n_radar, 1))

    # Nearest-neighbour distance from each radar return to the closest lidar
    # point in the LIDAR frame -- the direct geometric test of the extrinsic.
    nn_median = float("nan")
    nn_median_identity = float("nan")
    all_xyz = np.concatenate([d["xyz"] for d in details]) if details else None
    all_raw = np.concatenate([d["xyz_raw"] for d in details]) \
        if details else None
    if all_xyz is not None and all_xyz.shape[0] and scan.points.shape[0]:
        lidar_pts = np.asarray(scan.points, dtype=np.float64)[:, :3]
        # Subsample lidar for a tractable pairwise distance.  A coarse cap
        # inflates the distance (every radar return is then measured against a
        # sparser cloud), so keep it generous.
        step = max(1, lidar_pts.shape[0] // 20000)
        lp = lidar_pts[::step]

        def _nn(points):
            d = np.linalg.norm(points[:, None, :] - lp[None, :, :], axis=2)
            return float(np.median(d.min(axis=1)))

        nn_median = _nn(all_xyz)
        # What the SAME returns give with no transform at all.  Radar genuinely
        # detects long-range targets lidar never sees, so an absolute distance
        # is not evidence of a bug -- but the transform must still beat doing
        # nothing by a wide margin.  That ratio is the real signal.
        if all_raw is not None and all_raw.shape[0]:
            nn_median_identity = _nn(all_raw)

    fig, axes = plt.subplots(2, 2, figsize=(16, 7))
    ax = axes[0][0]
    ax.set_title("lidar range image (m) via LaserScan")
    im = ax.imshow(np.where(lidar_occ, lidar_range, np.nan), cmap="viridis",
                   aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[0][1]
    ax.set_title("lidar intensity + radar RCS overlay")
    ax.imshow(np.where(lidar_occ, lidar_int, np.nan), cmap="gray", aspect="auto")
    overlay = np.where(radar_occ, rcs, np.nan)
    im = ax.imshow(overlay, cmap="jet", aspect="auto", alpha=0.85,
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[1][0]
    ax.set_title("radar radial velocity overlay (m/s)")
    ax.imshow(np.where(lidar_occ, lidar_int, np.nan), cmap="gray", aspect="auto")
    lim = max(float(np.abs(vel).max()), 1e-6)
    im = ax.imshow(np.where(radar_occ, vel, np.nan), cmap="coolwarm",
                   aspect="auto", vmin=-lim, vmax=lim, alpha=0.85,
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[1][1]
    ax.set_title("top-down: lidar (grey) vs transformed radar (red)")
    lidar_pts = np.asarray(scan.points, dtype=np.float64)[:, :3]
    ax.scatter(lidar_pts[:, 0], lidar_pts[:, 1], s=0.2, c="0.7",
               label="lidar", linewidths=0)
    if all_xyz is not None and all_xyz.shape[0]:
        ax.scatter(all_xyz[:, 0], all_xyz[:, 1], s=6, c="red", label="radar",
                   linewidths=0)
    ax.set_xlim(-70, 70)
    ax.set_ylim(-70, 70)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    fig.suptitle("{}  (radar cells {} / lidar cells {} / overlap {:.1%}, "
                 "chance {:.1%})".format(tag, n_radar, int(lidar_occ.sum()),
                                         overlap, chance / max(n_radar, 1)))
    fig.tight_layout()
    path = os.path.join(out_dir, "overlay_{}.png".format(tag))
    fig.savefig(path, dpi=90)
    plt.close(fig)

    return {
        "tag": tag,
        "lidar_cells": int(lidar_occ.sum()),
        "radar_cells": n_radar,
        "overlap": overlap,
        "chance_overlap": chance / max(n_radar, 1),
        "nn_median_m": nn_median,
        "nn_median_identity_m": nn_median_identity,
        "rcs_min": float(rcs[radar_occ].min()) if n_radar else float("nan"),
        "rcs_max": float(rcs[radar_occ].max()) if n_radar else float("nan"),
        "vel_min": float(vel[radar_occ].min()) if n_radar else float("nan"),
        "vel_max": float(vel[radar_occ].max()) if n_radar else float("nan"),
        "figure": path,
        "channels": [
            {"channel": d["channel"], "n_raw": d["n_raw"],
             "n_filtered": d["n_filtered"], "n_cells": d["n_cells"]}
            for d in details],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--root", required=True,
                    help="nuScenes root (contains v1.0-*/ and samples/)")
    ap.add_argument("--out", default="radar_overlay",
                    help="output directory for the PNGs and the summary")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("-s", "--scene", required=True,
                    help="scene name, e.g. scene-0001")
    ap.add_argument("--frames", type=int, default=3,
                    help="how many keyframes of the scene to render")
    ap.add_argument("--channels", default=None,
                    help="comma-separated radar channels "
                         "(default: the arch config's radar_channels)")
    ap.add_argument("-a", "--config", default=os.path.join(
        _REPO, "networks", "fourdenoisenet.yml"),
        help="arch config, for the sensor block (with radar_channels)")
    args = ap.parse_args(argv)

    arch = _load_yaml(args.config)
    sensor_cfg = arch.get("dataset", {}).get("sensor", {})
    if args.channels:
        channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    else:
        channels = sensor_cfg.get("radar_channels", ["RADAR_FRONT"])
    radar = _radar_source()
    sensor = {
        "H": int(sensor_cfg.get("img_prop", {}).get("height", 32)),
        "W": int(sensor_cfg.get("img_prop", {}).get("width", 1024)),
        "fov_up": float(sensor_cfg.get("fov_up", 10.67)),
        "fov_down": float(sensor_cfg.get("fov_down", -30.67)),
    }

    os.makedirs(args.out, exist_ok=True)
    frames = keyframes_for_scene(args.root, args.version, args.scene)
    if not frames:
        raise SystemExit("scene {} has no keyframes in {}"
                         .format(args.scene, args.version))
    frames = frames[:args.frames]

    lines = []
    lines.append("scene {}  version {}  keyframes {}".format(
        args.scene, args.version, len(frames)))
    lines.append("radar channels: {}".format(", ".join(channels)))
    lines.append("projection: H={H} W={W} fov_up={fov_up} fov_down={fov_down}"
                 .format(**sensor))
    lines.append("")

    stats = []
    for (ts, token, scan_path) in frames:
        scan = make_scan(scan_path, sensor)
        rcs, vel, details = radar_images(args.root, args.version, args.scene,
                                         token, sensor, channels)
        tag = "{}_{}".format(args.scene, token)
        st = render_one(args.out, tag, scan, rcs, vel, details, sensor)
        stats.append(st)
        lines.append("{}".format(tag))
        for c in st["channels"]:
            lines.append("  {channel}: {n_raw} raw -> {n_filtered} after filters,"
                         " {n_cells} occupied cells".format(**c))
        lines.append("  lidar cells {lidar_cells}, radar cells {radar_cells},"
                     " overlap {overlap:.1%} (chance {chance_overlap:.1%})"
                     .format(**st))
        lines.append("  radar->nearest-lidar median {nn_median_m:.3f} m"
                     " (untransformed {nn_median_identity_m:.3f} m)"
                     .format(**st))
        lines.append("  RCS range [{rcs_min:.2f}, {rcs_max:.2f}],"
                     " velocity range [{vel_min:.2f}, {vel_max:.2f}] m/s"
                     .format(**st))
        lines.append("  figure {}".format(st["figure"]))
        lines.append("")

    # Verdict: compare the transformed registration against the SAME returns
    # with no transform at all.  An absolute threshold is not usable -- radar
    # legitimately sees long-range targets lidar never returns (measured: a
    # parking-lot scene sits ~2 m out, an open-road scene ~8 m out, both with
    # a correct transform), so the transform must beat doing nothing.
    #
    # Caveat: this ratio is only decisive on a real scene.  A dense full-360
    # cloud has a lidar return within ~a metre of ANY point, so even a rotated
    # (untransformed) radar return scores well; the ratio then compresses
    # toward 1 for a correct transform too.  Use the absolute nearest-neighbour
    # numbers, not this verdict, on synthetic fixtures.
    verdict = "unknown (no radar returns)"
    if stats:
        pairs = [(s["nn_median_m"], s["nn_median_identity_m"])
                 for s in stats if np.isfinite(s["nn_median_m"])
                 and np.isfinite(s["nn_median_identity_m"])]
        if pairs:
            m = float(np.median([p[0] for p in pairs]))
            mi = float(np.median([p[1] for p in pairs]))
            ratio = mi / max(m, 1e-9)
            if ratio >= 1.5:
                verdict = ("OK: the transform puts radar on lidar geometry "
                           "(median {:.2f} m vs {:.2f} m untransformed, "
                           "{:.1f}x better)".format(m, mi, ratio))
            else:
                verdict = ("SUSPECT: the transform barely improves the "
                           "registration ({:.2f} m vs {:.2f} m untransformed, "
                           "{:.1f}x) -- check radar_to_lidar_matrix and the "
                           "sample_data calibrated_sensor_token".format(
                               m, mi, ratio))
        else:
            m = float(np.median([s["nn_median_m"] for s in stats
                                 if np.isfinite(s["nn_median_m"])]))
            verdict = ("INCONCLUSIVE: radar is {:.2f} m from the nearest lidar "
                       "point, but no untransformed baseline was available to "
                       "compare against".format(m))
    lines.append("VERDICT: " + verdict)

    summary = os.path.join(args.out, "registration.txt")
    with open(summary, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nsummary written to {}".format(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
