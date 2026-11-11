__author__ = "Mario Bijelic"
__contact__ = "mario.bijelic@t-online.de"
__license__ = "CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)"

import os

import numpy as np

from sklearn.linear_model import RANSACRegressor


# --- vendored fix: sensor geometry for the ground-candidate band ------------
# Upstream's candidate band was tuned for SeeingThroughFog (an HDL-64E on a
# truck): `z < -1.55 & z > -1.86 - 0.01*x & 10 < x < 70 & |y| < 3`.  It has two
# properties that do not survive the move to nuScenes:
#   * it is BEHIND the sensor (`10 < x < 70` is forward-only) and keeps a +-3 m
#     lateral corridor, so it needs the ego to be driving down the middle of a
#     road, and
#   * its vertical window is ~0.3 m tall and follows a fixed slope.
# Measured over 1553 real nuScenes keyframes, that band yields ZERO candidate
# points on 32.8% of scans (median 25, and only 26% reach 500).  With too few
# points the RANSAC fit either throws or returns a wildly wrong plane -- probed
# fits reached h=+3.25 (a plane ABOVE the sensor) -- and the resulting
# |z.w + h| < 0.5 "ground" set is then degenerate.  Downstream that surfaced as
# a crash in augment() (`TypeError: expected non-empty vector for x` from
# np.polyfit), but it was corrupting the adaptive noise threshold long before it
# crashed.
#
# nuScenes' HDL-32E is a 360-degree sensor at a known mounting height, so the
# band is instead derived from that height: a generous vertical window around
# the road surface, out to mid range, with NO lateral corridor (a plane fit
# needs spread in y, and 360 degrees of coverage means the road surrounds the
# sensor).  Measured on the same scans: zero candidates on 0/86, a valid
# downward plane on 86/86, median ground set 13912, and fitted h in
# -2.22 .. -1.51 (physical: nuScenes LIDAR_TOP sits 1.84 m above the rear-axle
# ground plane).  Override with set_ground_band() if a different sensor is used.
GROUND_SENSOR_HEIGHT = -1.84      # nuScenes LIDAR_TOP; upstream default was -1.55
GROUND_BAND_DZ = (-0.6, 0.2)      # vertical window around the road surface, metres
GROUND_BAND_X = (3.0, 50.0)       # near range is ego returns, far range is sparse


def set_ground_band(sensor_height=None, dz=None, x_range=None):
    """Override the ground-candidate band (see the note above).

    :param sensor_height: height of the sensor above the road, in metres
    :param dz:             (min, max) offset from sensor_height to keep
    :param x_range:        (min, max) forward range to keep
    """
    global GROUND_SENSOR_HEIGHT, GROUND_BAND_DZ, GROUND_BAND_X
    if sensor_height is not None:
        GROUND_SENSOR_HEIGHT = float(sensor_height)
    if dz is not None:
        GROUND_BAND_DZ = tuple(float(v) for v in dz)
    if x_range is not None:
        GROUND_BAND_X = tuple(float(v) for v in x_range)


def calculate_plane(pointcloud, standart_height=None):
    """
    caluclates plane from loaded pointcloud
    returns the plane normal w and lidar height h.
    :param pointcloud: binary with x,y,z, coordinates
    :param standart_height: sensor height above the road; defaults to the
                            module-level GROUND_SENSOR_HEIGHT
    :return:           w, h
    """
    if standart_height is None:
        standart_height = GROUND_SENSOR_HEIGHT

    # Filter points which are close to ground based on mounting position
    # (vendored fix: see the GROUND_SENSOR_HEIGHT note above)
    z_lo = standart_height + GROUND_BAND_DZ[0]
    z_hi = standart_height + GROUND_BAND_DZ[1]
    valid_loc = (pointcloud[:, 2] > z_lo) & \
                (pointcloud[:, 2] < z_hi) & \
                (pointcloud[:, 0] > GROUND_BAND_X[0]) & \
                (pointcloud[:, 0] < GROUND_BAND_X[1])
    pc_rect = pointcloud[valid_loc]

    if pc_rect.shape[0] <= max(pc_rect.shape[1], 3):
        # --- vendored fix -------------------------------------------------
        # Upstream fell back to w = [0, 0, 1] here, i.e. a normal pointing UP.
        # Every other branch (and the callers, which test |z . w + h| to select
        # the ground) assume a normal pointing DOWN, with the plane at
        # -z = h.  Upstream never noticed because SeeingThroughFog scans always
        # had enough candidate points to take the fitted branch.  On nuScenes
        # 8 of 10 probed scans instead took this fallback and selected 750
        # points ABOVE the sensor as "ground", which then made
        # estimate_laser_parameters() blow up on a shape mismatch.  Fixed by
        # using the same downward normal as every other branch.
        w = [0, 0, -1.0]
        # Standard height from vehicle mounting position in dense
        h = standart_height
    else:
        try:
            # vendored fix: scikit-learn renamed this loss in 1.6
            # ('squared_loss' -> 'squared_error') and now REJECTS the old name
            # with InvalidParameterError.  Upstream pinned an older sklearn.
            #
            # vendored fix: RANSACRegressor samples its minimal subsets at
            # random, and upstream passed no random_state, so the fitted plane --
            # and therefore (via the adaptive noise threshold derived from it) the
            # SET OF POINTS `augment()` returns -- differed on every run.  Probed
            # on one real nuScenes scan: 3 consecutive fits gave intercepts
            # -1.739778 / -1.812708 / -1.792435, and two full `augment()` runs
            # over identical input returned 30976 vs 31229 points.  A generated
            # dataset must be reproducible, so pin the state.  Per-scan variety
            # is provided by the caller via `random.seed()` (see the snowfall
            # driver), which controls the particle-disk order `augment()` uses.
            reg = RANSACRegressor(loss='squared_error', max_trials=1000,
                                 random_state=0).fit(pc_rect[:, [0, 1]], pc_rect[:, 2])
            w = np.zeros(3)
            w[0] = reg.estimator_.coef_[0]
            w[1] = reg.estimator_.coef_[1]
            w[2] = -1.0
            h = reg.estimator_.intercept_
            w = w / np.linalg.norm(w)

        except Exception as error:
            # If error occurs fall back to flat earth assumption
            print(f'Was not able to estimate a ground plane ({error}). '
                  'Using default flat earth assumption')
            # vendored fix: same downward normal as the branch above
            w = [0, 0, -1.0]
            # Standard height from vehicle mounting position
            h = standart_height

    return w, h


def save_plane(destination_path, file_name, w_in, h_in, projection_matrix):

    w, h_projected = transform_results_to_camera_extrinsics(projection_matrix, w_in, h_in)

    lines = ['# Plane', 'Width 4', 'Height 1']

    plane_file = os.path.join(destination_path, file_name)
    result_lines = lines[:3]
    result_lines.append("{:e} {:e} {:e} {:e}".format(w[0], w[1], w[2], h_projected))
    result_str = '\n'.join(result_lines)
    with open(plane_file, 'w') as f:
        f.write(result_str)


def transform_results_to_camera_extrinsics(projection_matrix, w, h):
    """
    Transform estimated groundplane values to camera coordinates
    :param projection_matrix:  image projection matrix
    :param w: plane normal
    :param h: plane height
    :return: projected plane and height
    """
    w = np.matmul(projection_matrix[0:3, 0:3], np.asarray(w).transpose())
    h = np.matmul(projection_matrix, np.transpose([0, 0, h, 1]))[:3]

    h_projected = np.matmul(w, h)

    return w, h_projected
