#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
import time

import numpy as np
import math
import random
from scipy.spatial.transform import Rotation as R

class LaserScan:
    """Class that contains LaserScan with x,y,z,r"""
    EXTENSIONS_SCAN = ['.bin']

    def __init__(self, project=False, H=64, W=1024, fov_up=3.0, fov_down=-25.0,DA=False,flip_sign=False,rot=False,drop_points=False, jitter_x=0, jitter_y=0, jitter_z=0,
                 feature_dim=4, use_channels=4, beam_elevations=None):
        # feature_dim/use_channels describe the on-disk scan layout so the same
        # class reads both KITTI (Nx4: x,y,z,remission) and nuScenes
        # (Nx5: x,y,z,intensity,ring -- devkit keeps the first 4 columns).
        self.feature_dim = feature_dim
        self.use_channels = use_channels
        # beam_elevations: a dataset.nuscenes.beams.CalibratedBeams for a lidar
        # whose beams have been measured, i.e. a multi-beam scanner whose
        # returns must go to their own beam's row band instead of the
        # uniform-angle band.  None (the default, and what every KITTI run
        # passes) keeps the original uniform pitch mapping below.
        self.beam_elevations = beam_elevations
        self.project = project
        self.proj_H = H
        self.proj_W = W
        self.proj_fov_up = fov_up
        self.proj_fov_down = fov_down
        self.DA = DA
        self.flip_sign = flip_sign
        self.rot = rot
        self.drop_points = drop_points

        self.jitter_x = jitter_x
        self.jitter_y = jitter_y
        self.jitter_z = jitter_z

        self.reset()

    def reset(self):
        """ Reset scan members. """
        self.points = np.zeros((0, 3), dtype=np.float32)  # [m, 3]: x, y, z
        self.remissions = np.zeros((0, 1), dtype=np.float32)  # [m ,1]: remission
        # beam id of each point (nuScenes ring column); None when the caller
        # has no beam information.
        self.rings = None

        # projected range image - [H,W] range (-1 is no data)
        self.proj_range = np.full((self.proj_H, self.proj_W), -1,
                                  dtype=np.float32)

        # unprojected range (list of depths for each point)
        self.unproj_range = np.zeros((0, 1), dtype=np.float32)

        # projected point cloud xyz - [H,W,3] xyz coord (-1 is no data)
        self.proj_xyz = np.full((self.proj_H, self.proj_W, 3), -1,
                                dtype=np.float32)

        # projected remission - [H,W] intensity (-1 is no data)
        self.proj_remission = np.full((self.proj_H, self.proj_W), -1,
                                      dtype=np.float32)

        # projected index (for each pixel, what I am in the pointcloud)
        # [H,W] index (-1 is no data)
        self.proj_idx = np.full((self.proj_H, self.proj_W), -1,
                                dtype=np.int32)

        # for each point, where it is in the range image
        self.proj_x = np.zeros((0, 1), dtype=np.int32)  # [m, 1]: x
        self.proj_y = np.zeros((0, 1), dtype=np.int32)  # [m, 1]: y

        # mask containing for each pixel, if it contains a point or not
        self.proj_mask = np.zeros((self.proj_H, self.proj_W),
                                  dtype=np.int32)  # [H,W] mask

    def size(self):
        """ Return the size of the point cloud. """
        return self.points.shape[0]

    def __len__(self):
        return self.size()

    def open_scan(self, filename):
        """ Open raw scan and fill in attributes
        """
        # reset just in case there was an open structure
        self.reset()

        # check filename is string
        if not isinstance(filename, str):
            raise TypeError("Filename should be string type, "
                            "but was {type}".format(type=str(type(filename))))

        # check extension is a laserscan
        if not any(filename.endswith(ext) for ext in self.EXTENSIONS_SCAN):
            raise RuntimeError("Filename extension is not valid scan file.")

        # if all goes well, open pointcloud
        scan = np.fromfile(filename, dtype=np.float32)
        # feature_dim is the number of float32 columns stored per point:
        # KITTI is 4 (x,y,z,remission); nuScenes .pcd.bin is 5
        # (x,y,z,intensity,ring).  Everything past use_channels is dropped.
        scan = scan.reshape((-1, self.feature_dim))
        # The ring column is the beam id, so it is only worth keeping when there
        # are calibrated beams to map it onto -- it is not a range-image
        # feature, so it still leaves `scan`.
        rings = None
        if self.beam_elevations is not None and scan.shape[1] > 4:
            rings = np.copy(scan[:, 4])
        scan = scan[:, :self.use_channels]

        # put in attribute
        points = scan[:, 0:3]  # get xyz

        if scan.shape[1] > 3:
            remissions = scan[:, 3]  # get remission/intensity
        else:
            remissions = np.zeros(points.shape[0], dtype=np.float32)
        if self.drop_points is not False:
            self.points_to_drop = np.random.randint(0, len(points)-1,int(len(points)*self.drop_points))
            points = np.delete(points,self.points_to_drop,axis=0)
            remissions = np.delete(remissions,self.points_to_drop)
            if rings is not None:
                rings = np.delete(rings, self.points_to_drop)

        self.set_points(points, remissions, rings=rings)

    def set_points(self, points, remissions=None, rings=None):
        """ Set scan attributes (instead of opening from file)
        """
        # reset just in case there was an open structure
        self.reset()

        # check scan makes sense
        if not isinstance(points, np.ndarray):
            raise TypeError("Scan should be numpy array")

        # check remission makes sense
        if remissions is not None and not isinstance(remissions, np.ndarray):
            raise TypeError("Remissions should be numpy array")

        # beam ids, one per point, for a calibrated multi-beam lidar.  Use -1
        # for points with no beam (radar echoes, synthetic particles); those are
        # projected by elevation onto the nearest beam.
        if rings is not None and not isinstance(rings, np.ndarray):
            raise TypeError("Rings should be numpy array")
        self.rings = rings

        # put in attribute
        self.points = points  # get
        if self.flip_sign:
            self.points[:, 1] = -self.points[:, 1]
        if self.DA:
            jitter_x = self.jitter_x
            jitter_y = self.jitter_y
            jitter_z = self.jitter_z
            self.points[:, 0] += jitter_x
            self.points[:, 1] += jitter_y
            self.points[:, 2] += jitter_z
        if self.rot:
            # scipy >= 1.5 renamed as_dcm() to as_matrix(); support both.
            rot_mat = R.random(random_state=1234)
            rot_mat = rot_mat.as_matrix() if hasattr(rot_mat, 'as_matrix') else rot_mat.as_dcm()
            self.points = self.points @ rot_mat.T
        if remissions is not None:
            self.remissions = remissions  # get remission
            #if self.DA:
            #    self.remissions = self.remissions[::-1].copy()
        else:
            self.remissions = np.zeros((points.shape[0]), dtype=np.float32)

        # if projection is wanted, then do it and fill in the structure
        if self.project:
            self.do_range_projection()

    def do_range_projection(self):
        """ Project a pointcloud into a spherical projection image.projection.
            Function takes no arguments because it can be also called externally
            if the value of the constructor was not set (in case you change your
            mind about wanting the projection)
        """
        # laser parameters
        fov_up = self.proj_fov_up / 180.0 * np.pi  # field of view up in rad
        fov_down = self.proj_fov_down / 180.0 * np.pi  # field of view down in rad
        fov = abs(fov_down) + abs(fov_up)  # get field of view total in rad

        # get depth of all points
        depth = np.linalg.norm(self.points, 2, axis=1)

        # get scan components
        scan_x = self.points[:, 0]
        scan_y = self.points[:, 1]
        scan_z = self.points[:, 2]

        # get angles of all points
        yaw = -np.arctan2(scan_y, scan_x)
        pitch = np.arcsin(scan_z / depth)

        # get projections in image coords
        proj_x = 0.5 * (yaw / np.pi + 1.0)  # in [0.0, 1.0]
        proj_y = 1.0 - (pitch + abs(fov_down)) / fov  # in [0.0, 1.0]

        # scale to image size using angular resolution
        proj_x *= self.proj_W  # in [0.0, W]
        # A calibrated beam owns a row band, so the ring column decides the row
        # and the uniform-angle band above is only the fallback for points that
        # have no beam.  `rot` spins the cloud off its beams, so the beam rows
        # would describe a different geometry -- keep the uniform mapping there.
        if self.beam_elevations is not None and not self.rot:
            proj_y = self.beam_elevations.rows(self.points, self.rings)
        else:
            proj_y = proj_y * self.proj_H  # in [0.0, H]

        # round and clamp for use as index
        proj_x = np.floor(proj_x)
        proj_x = np.minimum(self.proj_W - 1, proj_x)
        proj_x = np.maximum(0, proj_x).astype(np.int32)  # in [0,W-1]
        self.proj_x = np.copy(proj_x)  # store a copy in orig order

        proj_y = np.floor(proj_y)
        proj_y = np.minimum(self.proj_H - 1, proj_y)
        proj_y = np.maximum(0, proj_y).astype(np.int32)  # in [0,H-1]
        self.proj_y = np.copy(proj_y)  # stope a copy in original order

        # copy of depth in original order
        self.unproj_range = np.copy(depth)

        # order in decreasing depth
        indices = np.arange(depth.shape[0])
        order = np.argsort(depth)[::-1]
        depth = depth[order]
        indices = indices[order]
        points = self.points[order]
        remission = self.remissions[order]
        proj_y = proj_y[order]
        proj_x = proj_x[order]

        # assing to images
        self.proj_range[proj_y, proj_x] = depth
        self.proj_xyz[proj_y, proj_x] = points
        self.proj_remission[proj_y, proj_x] = remission
        self.proj_idx[proj_y, proj_x] = indices
        # proj_idx restarts at 0 for every scan (indices = np.arange(N)), so
        # point index 0 is a VALID point and must not be masked out.
        self.proj_mask = (self.proj_idx >= 0).astype(np.int32)


class SemLaserScan(LaserScan):
    """Class that contains LaserScan with x,y,z,r,sem_label,sem_color_label,inst_label,inst_color_label"""
    EXTENSIONS_LABEL = ['.label']

    def __init__(self, sem_color_dict=None, project=False, H=64, W=1024, fov_up=3.0, fov_down=-25.0, 
                max_classes=300,DA=False,flip_sign=False,drop_points=False, jitter_x=0, jitter_y=0, jitter_z=0,
                feature_dim=4, use_channels=4, label_dtype=np.int32, label_has_instance=True,
                label_ext=None, beam_elevations=None):
        # label_dtype/label_has_instance: KITTI .label is int32 with the
        # semantic id in the low 16 bits and the instance id in the high 16;
        # nuScenes lidarseg is uint8 with one class id per point.
        self.label_dtype = label_dtype
        self.label_has_instance = label_has_instance
        # KITTI labels are `*.label`; nuScenes are `<token>_lidarseg.bin`.
        if label_ext is not None:
            self.EXTENSIONS_LABEL = [label_ext]
        super(SemLaserScan, self).__init__(project, H, W, fov_up, fov_down,DA=DA,flip_sign=flip_sign,drop_points=drop_points, 
                                            jitter_x=jitter_x, jitter_y=jitter_y, jitter_z=jitter_z,
                                            feature_dim=feature_dim, use_channels=use_channels,
                                            beam_elevations=beam_elevations)
        self.reset()

        # make semantic colors
        if sem_color_dict:
            # if I have a dict, make it
            max_sem_key = 0
            for key, data in sem_color_dict.items():
                if key + 1 > max_sem_key:
                    max_sem_key = key + 1
            self.sem_color_lut = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
            for key, value in sem_color_dict.items():
                self.sem_color_lut[key] = np.array(value, np.float32) / 255.0
        else:
            # otherwise make random
            max_sem_key = max_classes
            self.sem_color_lut = np.random.uniform(low=0.0,
                                                   high=1.0,
                                                   size=(max_sem_key, 3))
            # force zero to a gray-ish color
            self.sem_color_lut[0] = np.full((3), 0.1)

        # make instance colors
        max_inst_id = 100000
        self.inst_color_lut = np.random.uniform(low=0.0,
                                                high=1.0,
                                                size=(max_inst_id, 3))
        # force zero to a gray-ish color
        self.inst_color_lut[0] = np.full((3), 0.1)

    def reset(self):
        """ Reset scan members. """
        super(SemLaserScan, self).reset()

        # semantic labels
        self.sem_label = np.zeros((0, 1), dtype=np.int32)  # [m, 1]: label
        self.sem_label_color = np.zeros((0, 3), dtype=np.float32)  # [m ,3]: color

        # instance labels
        self.inst_label = np.zeros((0, 1), dtype=np.int32)  # [m, 1]: label
        self.inst_label_color = np.zeros((0, 3), dtype=np.float32)  # [m ,3]: color

        # projection color with semantic labels
        self.proj_sem_label = np.zeros((self.proj_H, self.proj_W),
                                       dtype=np.int32)  # [H,W]  label
        self.proj_sem_color = np.zeros((self.proj_H, self.proj_W, 3),
                                       dtype=np.float32)  # [H,W,3] color

        # projection color with instance labels
        self.proj_inst_label = np.zeros((self.proj_H, self.proj_W),
                                        dtype=np.int32)  # [H,W]  label
        self.proj_inst_color = np.zeros((self.proj_H, self.proj_W, 3),
                                        dtype=np.float32)  # [H,W,3] color

    def open_label(self, filename):
        """ Open raw scan and fill in attributes
        """
        # check filename is string
        if not isinstance(filename, str):
            raise TypeError("Filename should be string type, "
                            "but was {type}".format(type=str(type(filename))))

        # check extension is a laserscan
        if not any(filename.endswith(ext) for ext in self.EXTENSIONS_LABEL):
            raise RuntimeError("Filename extension is not valid label file.")

        # if all goes well, open label
        label = np.fromfile(filename, dtype=self.label_dtype)
        label = label.reshape((-1))

        if self.drop_points is not False:
            label = np.delete(label,self.points_to_drop)
        # set it
        self.set_label(label)

    def set_label(self, label):
        """ Set points for label not from file but from np
        """
        # check label makes sense
        if not isinstance(label, np.ndarray):
            raise TypeError("Label should be numpy array")

        self._store_sem_label(label)

    def open_label_raw(self, filename):
        """Like open_label, but never applies the instance-bit split.

        Used for *prediction* files, which are written as one whole class id
        per point (xentropy id for the network, raw dataset id for DROR).
        """
        # check filename is string
        if not isinstance(filename, str):
            raise TypeError("Filename should be string type, "
                            "but was {type}".format(type=str(type(filename))))

        # check extension is a laserscan
        if not any(filename.endswith(ext) for ext in self.EXTENSIONS_LABEL):
            raise RuntimeError("Filename extension is not valid label file.")

        # if all goes well, open label
        label = np.fromfile(filename, dtype=self.label_dtype)
        label = label.reshape((-1))

        if label.shape[0] != self.points.shape[0]:
            print("Points shape: ", self.points.shape)
            print("Label shape: ", label.shape)
            raise ValueError("Scan and Label don't contain same number of points")

        # keep every bit: predictions may exceed 16 bits and may be signed
        self.sem_label_raw = label.astype(np.int64)
        self.sem_label = self.sem_label_raw.astype(np.int32)
        self.inst_label = np.zeros_like(self.sem_label)

    def _store_sem_label(self, label):
        # only fill in attribute if the right size
        if label.shape[0] == self.points.shape[0]:
            if self.label_has_instance:
                self.sem_label = label & 0xFFFF  # semantic label in lower half
                self.inst_label = label >> 16  # instance id in upper half
            else:
                # nuScenes lidarseg: one plain class id per point, no instance.
                self.sem_label = label.astype(np.int32)
                self.inst_label = np.zeros_like(self.sem_label)
        else:
            print("Points shape: ", self.points.shape)
            print("Label shape: ", label.shape)
            raise ValueError("Scan and Label don't contain same number of points")

        # sanity check (only meaningful when the label packs instance+semantic)
        if self.label_has_instance:
            assert ((self.sem_label + (self.inst_label << 16) == label).all())

        if self.project:
            self.do_label_projection()

    def colorize(self):
        """ Colorize pointcloud with the color of each semantic label
        """
        self.sem_label_color = self.sem_color_lut[self.sem_label]
        self.sem_label_color = self.sem_label_color.reshape((-1, 3))

        self.inst_label_color = self.inst_color_lut[self.inst_label]
        self.inst_label_color = self.inst_label_color.reshape((-1, 3))

    def do_label_projection(self):
        # only map colors to labels that exist
        mask = self.proj_idx >= 0

        # semantics
        self.proj_sem_label[mask] = self.sem_label[self.proj_idx[mask]]
        self.proj_sem_color[mask] = self.sem_color_lut[self.sem_label[self.proj_idx[mask]]]

        # instances
        self.proj_inst_label[mask] = self.inst_label[self.proj_idx[mask]]
        self.proj_inst_color[mask] = self.inst_color_lut[self.inst_label[self.proj_idx[mask]]]
