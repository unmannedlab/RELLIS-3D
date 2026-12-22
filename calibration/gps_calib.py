"""GPS (GNSS/INS) to LiDAR / Camera / Multi-Sensor calibration for RELLIS-3D.

Supports VectorNav VN-300 Dual-Antenna GNSS/INS (``/vectornav/GPS`` NavSatFix and
``/vectornav/Odom`` Odometry):
    1. Exact WGS84 geodetic (lat, lon, alt) -> ECEF -> local East-North-Up (ENU) meters.
    2. Joint recovery of:
         * Geographic world alignment ``T_enu_world`` (maps LiDAR/Camera map -> ENU)
         * GPS-to-LiDAR time offset ``dt`` (``t_gps = t_lidar + dt``)
         * 3D GPS lever-arm ``t_lidar_gps`` in LiDAR body frame with Tikhonov prior
           regularization and SVD observability reporting
         * Rotation ``R_lidar_ins`` from dual-antenna ``/vectornav/Odom`` orientations
    3. Chaining through the multi-sensor calibration bundle to produce GPS/INS
       extrinsics to every sensor (Ouster, Velodyne, Basler RGB, Nerian Stereo, IMUs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import (
    invert_se3,
    make_se3,
    project_to_so3,
    se3_error,
    se3_to_summary,
    so3_exp,
    so3_log,
)
from .imu_calib import _estimate_time_offset_xcorr, _kabsch_so3


# WGS84 ellipsoid constants
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


@dataclass
class GpsStream:
    """Time-stamped GNSS geodetic measurements."""

    timestamps: np.ndarray  # (N,) seconds
    lat_deg: np.ndarray  # (N,) degrees
    lon_deg: np.ndarray  # (N,) degrees
    alt_m: np.ndarray  # (N,) meters


@dataclass
class GpsCalibResult:
    """Recovered GPS/GNSS-to-LiDAR world alignment, lever arm, and time offset."""

    T_enu_world: np.ndarray  # 4x4 SE(3) mapping LiDAR world frame -> local ENU frame
    t_lidar_gps: np.ndarray  # (3,) GPS reference lever arm in Ouster LiDAR body frame (m)
    R_lidar_ins: Optional[np.ndarray]  # 3x3 rotation from VN-300 INS frame -> Ouster LiDAR
    time_offset_sec: float  # dt such that t_gps = t_lidar + dt
    enu_origin_lla: Tuple[float, float, float]  # (lat0, lon0, alt0)
    pos_rmse_3d_m: float
    pos_rmse_horiz_m: float
    pos_rmse_vert_m: float
    pos_median_3d_m: float
    scale_ratio: float  # estimated scale check (should be ~1.000)
    lever_arm_singular_values: List[float]
    lever_arm_observable: bool
    num_samples: int

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "T_enu_world": se3_to_summary(self.T_enu_world),
            "t_lidar_gps_m": [round(float(v), 4) for v in self.t_lidar_gps],
            "time_offset_ms": round(self.time_offset_sec * 1000.0, 3),
            "enu_origin_lla": [round(float(v), 7) for v in self.enu_origin_lla],
            "pos_rmse_3d_m": round(self.pos_rmse_3d_m, 4),
            "pos_rmse_horiz_m": round(self.pos_rmse_horiz_m, 4),
            "pos_rmse_vert_m": round(self.pos_rmse_vert_m, 4),
            "pos_median_3d_m": round(self.pos_median_3d_m, 4),
            "scale_ratio": round(self.scale_ratio, 5),
            "lever_arm_singular_values": [round(float(v), 3) for v in self.lever_arm_singular_values],
            "lever_arm_observable": self.lever_arm_observable,
            "num_samples": self.num_samples,
        }
        if self.R_lidar_ins is not None:
            out["T_lidar_gps_ins"] = se3_to_summary(make_se3(self.R_lidar_ins, self.t_lidar_gps))
        return out


# ---------------------------------------------------------------------------
# Exact WGS84 Geodetic <-> ECEF <-> Local ENU Conversion
# ---------------------------------------------------------------------------


def lla_to_ecef(
    lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray
) -> np.ndarray:
    """Convert WGS84 (lat_deg, lon_deg, alt_m) to ECEF (N, 3) in meters."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    alt = np.asarray(alt_m, dtype=np.float64)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (N + alt) * cos_lat * np.cos(lon)
    y = (N + alt) * cos_lat * np.sin(lon)
    z = (N * (1.0 - _WGS84_E2) + alt) * sin_lat
    return np.column_stack([x, y, z])


def lla_to_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    origin_lla: Optional[Tuple[float, float, float]] = None,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Convert WGS84 LLA stream to local East-North-Up (ENU) coordinates in meters."""
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    alt = np.asarray(alt_m, dtype=np.float64)
    if origin_lla is None:
        origin_lla = (float(lat[0]), float(lon[0]), float(alt[0]))
    lat0, lon0, alt0 = origin_lla

    ecef = lla_to_ecef(lat, lon, alt)
    ecef0 = lla_to_ecef(np.array([lat0]), np.array([lon0]), np.array([alt0]))[0]
    d = ecef - ecef0[None, :]

    rlat0 = np.radians(lat0)
    rlon0 = np.radians(lon0)
    slat, clat = np.sin(rlat0), np.cos(rlat0)
    slon, clon = np.sin(rlon0), np.cos(rlon0)
    R_enu_ecef = np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=np.float64,
    )
    return d @ R_enu_ecef.T, origin_lla


# ---------------------------------------------------------------------------
# GPS / GNSS-INS to LiDAR Calibration
# ---------------------------------------------------------------------------


def _umeyama_se3_and_scale(
    dst_pts: np.ndarray, src_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Kabsch/Umeyama alignment: dst ~ R @ src + t (plus scale check)."""
    mu_s = np.mean(src_pts, axis=0)
    mu_d = np.mean(dst_pts, axis=0)
    sc = src_pts - mu_s
    dc = dst_pts - mu_d
    cov = (sc.T @ dc) / float(src_pts.shape[0])
    U, S, Vt = np.linalg.svd(cov)
    d_sign = np.ones(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        d_sign[2] = -1.0
    R = project_to_so3(Vt.T @ np.diag(d_sign) @ U.T)
    var_s = float(np.mean(np.sum(sc * sc, axis=1)))
    scale = float(np.sum(S * d_sign) / max(var_s, 1e-12))
    t = mu_d - R @ mu_s
    return R, t, scale


def calibrate_gps_to_lidar(
    lidar_timestamps: np.ndarray,
    lidar_poses: np.ndarray,
    gps: GpsStream,
    t_lidar_gps_prior: Optional[np.ndarray] = None,
    ins_odom_timestamps: Optional[np.ndarray] = None,
    ins_odom_quats_xyzw: Optional[np.ndarray] = None,
    max_offset_sec: float = 0.5,
    lever_arm_prior_weight: float = 0.25,
    origin_lla: Optional[Tuple[float, float, float]] = None,
) -> GpsCalibResult:
    """Recover ``T_enu_world``, GPS lever arm ``t_lidar_gps``, time offset ``dt``, and INS rotation.

    Model:
        p_ENU(t_k + dt) = R_enu_W @ (p_W(t_k) + R_W_L(t_k) @ t_lidar_gps) + t_enu_W

    Args:
        lidar_timestamps: (M,) timestamps matching ``lidar_poses``.
        lidar_poses: (M, 4, 4) ``T_world_lidar`` trajectory poses.
        gps: ``GpsStream`` from ``/vectornav/GPS``.
        t_lidar_gps_prior: optional (3,) prior lever arm in Ouster frame (e.g. ``[0.45, 0, -0.07]``
            from Warthog URDF) used to anchor weakly-observable axes (such as Z on flat terrain).
        ins_odom_timestamps, ins_odom_quats_xyzw: optional dual-antenna VN-300 ``/vectornav/Odom``
            orientations for independent 3-DOF ``R_lidar_ins`` recovery.
    """
    t_L = np.asarray(lidar_timestamps, dtype=np.float64).ravel()
    poses = np.asarray(lidar_poses, dtype=np.float64)
    if poses.shape[0] != t_L.size or t_L.size < 6:
        raise ValueError("Need >= 6 matching LiDAR poses and timestamps.")

    # Filter strictly increasing valid GPS timestamps (skip lat=0/lon=0 no-fix points)
    valid_gps = (np.abs(gps.lat_deg) > 1e-3) & (np.abs(gps.lon_deg) > 1e-3)
    t_g = gps.timestamps[valid_gps]
    lat = gps.lat_deg[valid_gps]
    lon = gps.lon_deg[valid_gps]
    alt = gps.alt_m[valid_gps]
    keep = np.concatenate([[True], np.diff(t_g) > 1e-6])
    t_g, lat, lon, alt = t_g[keep], lat[keep], lon[keep], alt[keep]
    if t_g.size < 10:
        raise RuntimeError("Insufficient valid GPS fix samples.")

    enu, orig_lla = lla_to_enu(lat, lon, alt, origin_lla=origin_lla)
    enu_spline = PchipInterpolator(t_g, enu, axis=0)

    # Overlap window
    t_lo = max(float(t_L[0]), float(t_g[0]) + max_offset_sec)
    t_hi = min(float(t_L[-1]), float(t_g[-1]) - max_offset_sec)
    m = (t_L >= t_lo) & (t_L <= t_hi)
    if np.count_nonzero(m) < 6:
        # Relax margin if bag is short
        t_lo = max(float(t_L[0]), float(t_g[0]) + 0.02)
        t_hi = min(float(t_L[-1]), float(t_g[-1]) - 0.02)
        m = (t_L >= t_lo) & (t_L <= t_hi)
        max_offset_sec = min(max_offset_sec, 0.02)
    t_L_v = t_L[m]
    poses_v = poses[m]
    p_L = poses_v[:, :3, 3]
    R_WL = poses_v[:, :3, :3]

    # Step 1: Time-offset init via linear speed profile cross-correlation
    dt_l = np.maximum(np.diff(t_L_v), 1e-4)
    spd_L = np.linalg.norm(np.diff(p_L, axis=0), axis=1) / dt_l
    t_L_mid = 0.5 * (t_L_v[:-1] + t_L_v[1:])
    dt_g = np.maximum(np.diff(t_g), 1e-4)
    spd_G = np.linalg.norm(np.diff(enu, axis=0), axis=1) / dt_g
    t_g_mid = 0.5 * (t_g[:-1] + t_g[1:])
    dt_init = _estimate_time_offset_xcorr(
        t_L_mid, spd_L, t_g_mid, spd_G, max_offset_sec=max_offset_sec, resample_hz=50.0
    )

    # Step 2: Closed-form Kabsch / Umeyama alignment for T_enu_world
    p_G_init = enu_spline(t_L_v + dt_init)
    R0, t0, scale_ratio = _umeyama_se3_and_scale(p_G_init, p_L)

    # Check lever-arm observability: variation of (R_WL_k - mean(R_WL)) across trajectory
    R_mean = np.mean(R_WL, axis=0)
    A_lever = np.vstack([R_WL[k] - R_mean for k in range(len(R_WL))])
    svals = np.linalg.svd(A_lever, compute_uv=False).tolist()
    lever_observable = len(svals) == 3 and svals[1] > 1.5  # horizontal X/Y observable under yaw turns

    t_prior = (
        np.asarray(t_lidar_gps_prior, dtype=np.float64).reshape(3)
        if t_lidar_gps_prior is not None
        else np.zeros(3, dtype=np.float64)
    )

    # Step 3: Joint Huber nonlinear least squares for [dphi_enu_W(3), dt_enu_W(3), t_lidar_gps(3), dt(1)]
    reg_w = float(lever_arm_prior_weight) * np.sqrt(float(len(t_L_v)))

    def _residuals(x: np.ndarray) -> np.ndarray:
        R_ew = so3_exp(x[:3]) @ R0
        t_ew = t0 + x[3:6]
        t_lg = x[6:9]
        dt = float(np.clip(x[9], -max_offset_sec, max_offset_sec))

        # Predicted ENU position of GPS antenna: R_ew @ (p_L + R_WL @ t_lg) + t_ew
        p_ant_W = p_L + np.einsum("mij,j->mi", R_WL, t_lg)
        pred_enu = p_ant_W @ R_ew.T + t_ew[None, :]
        meas_enu = enu_spline(t_L_v + dt)
        r_pos = (pred_enu - meas_enu).ravel()
        r_prior = reg_w * (t_lg - t_prior)
        return np.concatenate([r_pos, r_prior])

    x0 = np.concatenate([np.zeros(6), t_prior, [dt_init]])
    opt = least_squares(_residuals, x0, loss="huber", f_scale=0.35, x_scale="jac", max_nfev=250)

    R_opt = project_to_so3(so3_exp(opt.x[:3]) @ R0)
    t_opt = t0 + opt.x[3:6]
    t_lg_opt = opt.x[6:9]
    dt_opt = float(np.clip(opt.x[9], -max_offset_sec, max_offset_sec))

    # Final position residuals
    p_ant_W = p_L + np.einsum("mij,j->mi", R_WL, t_lg_opt)
    pred_enu = p_ant_W @ R_opt.T + t_opt[None, :]
    meas_enu = enu_spline(t_L_v + dt_opt)
    err_vec = pred_enu - meas_enu
    err_3d = np.linalg.norm(err_vec, axis=1)
    err_h = np.linalg.norm(err_vec[:, :2], axis=1)
    err_v = np.abs(err_vec[:, 2])

    # Optional Step 4: Dual-antenna VN-300 /vectornav/Odom rotation hand-eye -> R_lidar_ins
    R_lidar_ins = None
    if ins_odom_timestamps is not None and ins_odom_quats_xyzw is not None:
        t_o = np.asarray(ins_odom_timestamps, dtype=np.float64)
        q_o = np.asarray(ins_odom_quats_xyzw, dtype=np.float64)
        # Normalize & match nearest INS orientation for each LiDAR pose
        q_norms = np.linalg.norm(q_o, axis=1)
        ok_q = q_norms > 0.5
        if np.count_nonzero(ok_q) >= 10:
            t_o = t_o[ok_q]
            Rs_ins = Rotation.from_quat(q_o[ok_q] / q_norms[ok_q, None]).as_matrix()
            rv_L, rv_I = [], []
            for k in range(len(t_L_v) - 1):
                i0 = int(np.argmin(np.abs(t_o - (t_L_v[k] + dt_opt))))
                i1 = int(np.argmin(np.abs(t_o - (t_L_v[k + 1] + dt_opt))))
                if abs(t_o[i0] - (t_L_v[k] + dt_opt)) < 0.05 and abs(t_o[i1] - (t_L_v[k + 1] + dt_opt)) < 0.05:
                    dR_l = R_WL[k].T @ R_WL[k + 1]
                    dR_i = Rs_ins[i0].T @ Rs_ins[i1]
                    rl = so3_log(dR_l)
                    ri = so3_log(dR_i)
                    if np.linalg.norm(rl) > np.radians(1.0):
                        rv_L.append(rl)
                        rv_I.append(ri)
            if len(rv_L) >= 4:
                R_lidar_ins = _kabsch_so3(np.array(rv_L), np.array(rv_I))

    return GpsCalibResult(
        T_enu_world=make_se3(R_opt, t_opt),
        t_lidar_gps=t_lg_opt,
        R_lidar_ins=R_lidar_ins,
        time_offset_sec=dt_opt,
        enu_origin_lla=orig_lla,
        pos_rmse_3d_m=float(np.sqrt(np.mean(err_3d * err_3d))),
        pos_rmse_horiz_m=float(np.sqrt(np.mean(err_h * err_h))),
        pos_rmse_vert_m=float(np.sqrt(np.mean(err_v * err_v))),
        pos_median_3d_m=float(np.median(err_3d)),
        scale_ratio=scale_ratio,
        lever_arm_singular_values=svals,
        lever_arm_observable=lever_observable,
        num_samples=int(len(t_L_v)),
    )
