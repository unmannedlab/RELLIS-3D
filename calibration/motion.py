"""Sensor motion between exposures, for depth maps that line up with the images.

The three sensors behind a RELLIS-3D depth map do not measure at the same moment:

    * the Ouster OS1-64 sweeps for 100 ms, every point has its own time (field ``t`` of the cloud);
    * the Nerian stereo pair exposes at one moment, the Basler camera at another;
    * the camera stamps in the bags are 1.5 ms early against the Ouster clock.

The vehicle moves in between. This module removes that motion, given the scan poses of a
sequence (``poses.txt`` and ``times.txt`` of the ``2026-12-24b`` pose release) and the
calibration file that carries the clock offsets (``2026-12-24b`` or later):

    * every Ouster point is moved into the Ouster frame at the stereo exposure;
    * the left-camera -> Basler transform of a frame includes the motion of the rig between
      the stereo exposure and the Basler exposure.

Between two scan poses the position follows a cubic spline. The rotation follows the Ouster
gyro and is pinned to the scan poses, so a 10 Hz pose file is enough for the 100 Hz detail.

``generate-depth --poses ...`` uses this module; the ``2026-12-24c`` depth maps were rendered
this way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
import yaml

from .geometry import PathLike, load_poses_txt

# Bias of the Ouster gyro in rad/s (IMU axes), estimated in the calibration run of December 2026.
# Its effect is small: the rotation is pinned to a scan pose every 0.1 s.
OS1_GYRO_BIAS_RAD_S: Tuple[float, float, float] = (-0.0188, -0.0312, 0.003)

GYRO_STEP_S = 0.005  # integration step of the gyro
CLOUD_POSE_STEP_S = 0.0025  # spacing of the poses a cloud is moved with
MIN_POINT_RANGE_M = 0.3  # nearer returns (and empty returns at the origin) are left as they are
NAME_STAMP_TOLERANCE_S = 0.0015  # a file name carries its stamp rounded to the millisecond


def load_pose_knots(poses_txt: PathLike, times_txt: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """Load ``(times, T_world_os1)`` from a pose file and the matching time file.

    Rows at the start or the end that repeat the same pose are placeholders for scans outside
    the estimated trajectory (the ``2026-12-24b`` files hold the first pose for the two or three
    scans before the trajectory starts). They are dropped, so that the motion there is
    extrapolated from the trajectory instead of being taken as standing still.
    """
    poses = load_poses_txt(poses_txt)
    times = np.loadtxt(times_txt, dtype=np.float64).ravel()
    if poses.shape[0] != times.shape[0]:
        raise ValueError(
            f"{poses_txt} has {poses.shape[0]} poses but {times_txt} has {times.shape[0]} times"
        )
    lo, hi = 0, poses.shape[0]
    while hi - lo > 2 and np.array_equal(poses[lo], poses[lo + 1]):
        lo += 1
    if lo > 0:
        lo += 1  # the last repeated row is a placeholder as well
    n_end = 0
    while hi - lo > 2 and np.array_equal(poses[hi - 1], poses[hi - 2]):
        hi -= 1
        n_end += 1
    if n_end > 0:
        hi -= 1
    times, poses = times[lo:hi], poses[lo:hi]
    if times.shape[0] < 4:
        raise ValueError(f"{poses_txt}: at least four distinct poses are needed")
    if not np.all(np.diff(times) > 0.0):
        raise ValueError(f"{times_txt}: pose times must increase")
    return times, poses


class GyroShapedTrajectory:
    """Continuous pose from discrete poses: cubic position, gyro-shaped rotation pinned to the poses.

    ``times`` are seconds, ``poses`` are ``T_world_sensor``. ``gyro_times`` and ``gyro`` (N x 3,
    rad/s in the sensor frame) are optional; without them the rotation is interpolated between
    the poses. Outside the poses the position continues in a straight line and the rotation
    follows the gyro alone.
    """

    def __init__(
        self,
        times: np.ndarray,
        poses: np.ndarray,
        gyro_times: Optional[np.ndarray] = None,
        gyro: Optional[np.ndarray] = None,
    ) -> None:
        self.t = np.asarray(times, dtype=np.float64)
        self.T = np.asarray(poses, dtype=np.float64)
        self._position = CubicSpline(self.t, self.T[:, :3, 3])
        self._slerp = Slerp(self.t, Rotation.from_matrix(self.T[:, :3, :3]))
        self.has_gyro = gyro is not None and gyro_times is not None and len(gyro_times) >= 2
        if self.has_gyro:
            gt = np.asarray(gyro_times, dtype=np.float64)
            w = np.asarray(gyro, dtype=np.float64)
            h = GYRO_STEP_S
            tg = np.arange(self.t[0] - 0.3, self.t[-1] + 0.3, h)
            step = np.stack([np.interp(tg + h / 2, gt, w[:, k]) for k in range(3)], 1) * h
            inc = Rotation.from_rotvec(step).as_matrix()
            Q = [np.eye(3)]
            for k in range(len(tg) - 1):
                Q.append(Q[-1] @ inc[k])
            self._tg = tg
            self._gyro_rot = Slerp(tg, Rotation.from_matrix(np.array(Q)))
            # what is left between the poses and the integrated gyro changes slowly
            self._pin = Slerp(
                self.t, Rotation.from_matrix(self.T[:, :3, :3]) * self._gyro_rot(self.t).inv()
            )

    def pose(self, t: Any) -> np.ndarray:
        """``T_world_sensor`` at the times ``t`` (N x 4 x 4)."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        tc = np.clip(t, self.t[0], self.t[-1])
        if self.has_gyro:
            R = self._pin(tc) * self._gyro_rot(np.clip(t, self._tg[0], self._tg[-1]))
        else:
            R = self._slerp(tc)
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = R.as_matrix()
        T[:, :3, 3] = self._position(tc) + (t - tc)[:, None] * self._position(tc, 1)
        return T


class SequenceMotion:
    """Ouster pose at any time of one sequence, and what follows from it for one depth frame.

    Times passed in are stamps as found in the bag (``header.stamp``); the clock offsets of the
    calibration file are applied here (``true_time = header.stamp - stamp_late``).
    """

    def __init__(
        self,
        pose_times: np.ndarray,
        poses: np.ndarray,
        T_os1_left: np.ndarray,
        T_os1_pylon: np.ndarray,
        nerian_late_s: float = 0.0,
        pylon_late_s: float = 0.0,
        gyro_times: Optional[np.ndarray] = None,
        gyro_os1: Optional[np.ndarray] = None,
        basler_stamps: Optional[np.ndarray] = None,
    ) -> None:
        pose_times = np.asarray(pose_times, dtype=np.float64)
        # work in seconds after a whole second near the start: Unix times leave too few digits
        self.t0 = float(np.floor(pose_times[0]))
        gt = None if gyro_times is None else np.asarray(gyro_times, dtype=np.float64) - self.t0
        self.traj = GyroShapedTrajectory(pose_times - self.t0, poses, gt, gyro_os1)
        self.basler_stamps = (
            np.zeros(0, dtype=np.float64)
            if basler_stamps is None
            else np.sort(np.asarray(basler_stamps, dtype=np.float64))
        )
        self.nerian_late_s = float(nerian_late_s)
        self.pylon_late_s = float(pylon_late_s)
        self.T_os1_left = np.asarray(T_os1_left, dtype=np.float64)
        self.T_pylon_os1 = np.linalg.inv(np.asarray(T_os1_pylon, dtype=np.float64))

    @classmethod
    def from_files(
        cls,
        bundle_yaml: PathLike,
        poses_txt: PathLike,
        times_txt: PathLike,
        sequence: Optional[str] = None,
        gyro_times: Optional[np.ndarray] = None,
        gyro_imu: Optional[np.ndarray] = None,
        basler_stamps: Optional[np.ndarray] = None,
        gyro_bias: Optional[Sequence[float]] = OS1_GYRO_BIAS_RAD_S,
    ) -> "SequenceMotion":
        """Build from a calibration file and the pose files of one sequence.

        ``gyro_imu`` is the angular velocity of ``/os1_cloud_node/imu`` as recorded (IMU axes);
        it is turned into the Ouster frame with ``os1_imu`` of the calibration file.
        """
        bundle = yaml.safe_load(Path(bundle_yaml).read_text(encoding="utf-8"))
        tfs = dict(bundle["transforms_T_anchor_sensor"])
        per_seq = (bundle.get("transforms_T_anchor_sensor_by_sequence") or {}).get(
            str(sequence), {}
        )
        tfs.update(per_seq)

        late = (bundle.get("clock") or {}).get("stamp_late_ms")
        if late is None:
            warnings.warn(
                f"{bundle_yaml} has no clock block: camera stamps are taken as exact. "
                "Use a calibration file of 2026-12-24b or later.",
                stacklevel=2,
            )
            late = {}

        gyro_os1 = None
        if gyro_times is not None and gyro_imu is not None and len(gyro_times) >= 2:
            if "os1_imu" in tfs:
                R_os1_imu = np.asarray(tfs["os1_imu"], dtype=np.float64)[:3, :3]
                bias = np.zeros(3) if gyro_bias is None else np.asarray(gyro_bias, dtype=np.float64)
                gyro_os1 = (np.asarray(gyro_imu, dtype=np.float64) - bias) @ R_os1_imu.T
            else:
                warnings.warn(
                    f"{bundle_yaml} has no os1_imu transform: the gyro is not used, the rotation "
                    "is interpolated between the poses.",
                    stacklevel=2,
                )
        pose_times, poses = load_pose_knots(poses_txt, times_txt)
        return cls(
            pose_times,
            poses,
            T_os1_left=np.asarray(tfs["nerian_left"], dtype=np.float64),
            T_os1_pylon=np.asarray(tfs["pylon_camera"], dtype=np.float64),
            nerian_late_s=float(late.get("nerian", 0.0)) * 1e-3,
            pylon_late_s=float(late.get("pylon_camera", 0.0)) * 1e-3,
            gyro_times=None if gyro_os1 is None else gyro_times,
            gyro_os1=gyro_os1,
            basler_stamps=basler_stamps,
        )

    def pose(self, t_abs: Any) -> np.ndarray:
        """``T_world_os1`` at the Ouster-clock times ``t_abs`` (N x 4 x 4)."""
        return self.traj.pose(np.atleast_1d(t_abs) - self.t0)

    def stereo_time(self, nerian_stamp: float) -> float:
        """Exposure time of a stereo pair from its stamp."""
        return float(nerian_stamp) - self.nerian_late_s

    def basler_time(self, name_ts: float) -> Tuple[float, float]:
        """Exposure time of the Basler frame whose file name carries ``name_ts``.

        The name holds the stamp rounded to a millisecond; the exact stamp is looked up among
        the stamps read from the bag. Returns ``(exposure_time, exact_stamp - name_ts)``.
        """
        cam = self.basler_stamps
        stamp = float(name_ts)
        if cam.shape[0] >= 2:
            i = int(np.clip(np.searchsorted(cam, name_ts), 1, len(cam) - 1))
            j = i if abs(cam[i] - name_ts) < abs(cam[i - 1] - name_ts) else i - 1
            if abs(cam[j] - name_ts) < NAME_STAMP_TOLERANCE_S:
                stamp = cam[j]
        elif cam.shape[0] == 1 and abs(cam[0] - name_ts) < NAME_STAMP_TOLERANCE_S:
            stamp = cam[0]
        return float(stamp - self.pylon_late_s), float(stamp - name_ts)

    def move_cloud(
        self, points: np.ndarray, cloud_stamp: float, t_ref: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Move an Ouster cloud into the Ouster frame at ``t_ref``.

        ``points`` is N x 5 (x, y, z, intensity, seconds after ``cloud_stamp``). Returns the moved
        copy and the mask of the points that were moved.
        """
        x = points[:, :3]
        m = (x * x).sum(1) > MIN_POINT_RANGE_M**2
        out = points.copy()
        if not m.any():
            return out, m
        tp = cloud_stamp + points[m, 4]
        h = CLOUD_POSE_STEP_S
        tk = np.arange(tp.min() - h, tp.max() + 2 * h, h)
        T = np.linalg.inv(self.pose(t_ref)[0]) @ self.pose(tk)
        f = (tp - tk[0]) / h
        k = np.clip(np.floor(f).astype(int), 0, len(tk) - 2)
        a = (f - k)[:, None]
        xm = x[m]
        y0 = np.einsum("nij,nj->ni", T[k, :3, :3], xm) + T[k, :3, 3]
        y1 = np.einsum("nij,nj->ni", T[k + 1, :3, :3], xm) + T[k + 1, :3, 3]
        out[m, :3] = (1 - a) * y0 + a * y1
        return out, m

    def T_pylon_left(self, t_basler: float, t_stereo: float) -> Tuple[np.ndarray, np.ndarray]:
        """Left stereo camera at its exposure -> Basler camera at its exposure.

        Also returns the motion of the Ouster between the two exposures.
        """
        Tb, Tn = self.pose(t_basler)[0], self.pose(t_stereo)[0]
        rel = np.linalg.inv(Tb) @ Tn
        return self.T_pylon_os1 @ np.linalg.inv(Tb) @ Tn @ self.T_os1_left, rel

    def correct_frame(
        self,
        target_ts: float,
        nerian_stamp: float,
        os1_stamp: Optional[float],
        os1_points: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], np.ndarray, Dict[str, Any]]:
        """Motion correction of one depth frame.

        Returns the Ouster points at the stereo exposure, the left -> Basler transform of this
        frame and a few numbers for the frame record.
        """
        t_stereo = self.stereo_time(nerian_stamp)
        t_basler, name_err = self.basler_time(target_ts)
        meta: Dict[str, Any] = {"stamp_minus_name_ms": round(name_err * 1e3, 3)}
        pts = os1_points
        if pts is not None and pts.shape[0] > 0 and os1_stamp is not None:
            if pts.shape[1] < 5:
                raise ValueError("motion correction needs the per-point time as the fifth column")
            moved, m = self.move_cloud(pts, float(os1_stamp), t_stereo)
            # the part of the sweep the cameras look at (they face the Ouster's -x)
            fwd = m & (pts[:, 0] < -2.0) & (np.abs(pts[:, 1]) < -0.6 * pts[:, 0])
            if fwd.any():
                meta["lidar_minus_stereo_ms"] = round(
                    float(np.median(os1_stamp + pts[fwd, 4]) - t_stereo) * 1e3, 2
                )
                meta["lidar_moved_cm"] = round(
                    float(np.median(np.linalg.norm(moved[fwd, :3] - pts[fwd, :3], axis=1))) * 100,
                    2,
                )
            pts = moved
        T_pl, rel = self.T_pylon_left(t_basler, t_stereo)
        meta["basler_minus_stereo_ms"] = round((t_basler - t_stereo) * 1e3, 2)
        meta["rig_turn_deg"] = round(
            float(np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1)))), 4
        )
        meta["rig_move_cm"] = round(float(np.linalg.norm(rel[:3, 3])) * 100, 2)
        return pts, T_pl, meta
