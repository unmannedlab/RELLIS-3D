"""Targetless IMU <-> LiDAR/Camera & Multi-IMU extrinsic + time-offset recovery.

Supports all three RELLIS-3D IMUs:
    * VectorNav VN-300 (/vectornav/IMU)
    * Ouster OS1 embedded IMU (/os1_cloud_node/imu)
    * Clearpath Warthog embedded IMU (/imu/data_raw)

Algorithms:
    1. ``calibrate_imu_to_imu``:
       Recovers relative rotation ``R_a_b``, time offset ``dt`` (t_a = t_b + dt),
       and gyroscope bias between two IMUs via cross-correlation + Kabsch SVD
       + Huber nonlinear least squares.
    2. ``calibrate_imu_to_lidar``:
       Recovers ``T_lidar_imu = (R_L_I, t_L_I)``, gyroscope bias, and sub-millisecond
       time offset ``dt`` from LiDAR odometry poses (``poses.txt`` or ICP) + IMU stream:
         * Time offset via angular-velocity-magnitude cross-correlation + Brent polish
         * Extrinsic rotation via closed-form SO(3) hand-eye (Park-Martin / Kabsch)
           followed by joint Huber refinement of (R_L_I, b_g, dt)
         * Lever-arm translation t_L_I via centripetal + tangential acceleration
           kinematics with Tikhonov prior regularization and SVD observability report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import savgol_filter

from .geometry import (
    make_se3,
    project_to_so3,
    se3_error,
    se3_to_summary,
    skew,
    so3_exp,
    so3_log,
)
from .io_rellis import ImuStream


@dataclass
class ImuImuResult:
    """Calibration between IMU B and IMU A: omega_A(t + dt) ~ R_a_b @ (omega_B(t) - bias_b)."""

    R_a_b: np.ndarray  # 3x3 rotation mapping vectors from IMU B -> IMU A
    time_offset_sec: float  # dt such that t_a = t_b + dt
    gyro_bias_diff: np.ndarray  # (3,) bias difference in IMU B frame
    initial_gyro_rmse_rads: float
    final_gyro_rmse_rads: float

    def summary(self) -> Dict[str, object]:
        return {
            "T_a_b": se3_to_summary(make_se3(self.R_a_b, np.zeros(3))),
            "time_offset_ms": round(self.time_offset_sec * 1000.0, 3),
            "gyro_bias_diff_rads": [round(float(v), 6) for v in self.gyro_bias_diff],
            "initial_gyro_rmse_rads": round(self.initial_gyro_rmse_rads, 5),
            "final_gyro_rmse_rads": round(self.final_gyro_rmse_rads, 5),
        }


@dataclass
class ImuLidarResult:
    """Calibration between IMU and LiDAR (or Camera): T_lidar_imu, time offset, and lever arm."""

    T_lidar_imu: np.ndarray  # 4x4 SE(3) mapping IMU frame -> LiDAR frame
    time_offset_sec: float  # dt such that t_imu_aligned = t_lidar + dt
    gyro_bias: np.ndarray  # (3,) rad/s
    accel_bias: np.ndarray  # (3,) m/s^2
    initial_rot_rmse_deg: float
    final_rot_rmse_deg: float
    lever_arm_singular_values: List[float]
    lever_arm_observable: bool
    num_intervals: int
    delta_from_init: Optional[Dict[str, object]] = None

    def summary(self) -> Dict[str, object]:
        return {
            "T_lidar_imu": se3_to_summary(self.T_lidar_imu),
            "time_offset_ms": round(self.time_offset_sec * 1000.0, 3),
            "gyro_bias_rads": [round(float(v), 6) for v in self.gyro_bias],
            "accel_bias_mps2": [round(float(v), 5) for v in self.accel_bias],
            "initial_rot_rmse_deg": round(self.initial_rot_rmse_deg, 4),
            "final_rot_rmse_deg": round(self.final_rot_rmse_deg, 4),
            "lever_arm_singular_values": [round(float(v), 4) for v in self.lever_arm_singular_values],
            "lever_arm_observable": self.lever_arm_observable,
            "num_intervals": self.num_intervals,
            "delta_from_init": self.delta_from_init,
        }


# ---------------------------------------------------------------------------
# Helpers: Interpolation, Cross-Correlation, Kabsch SVD, SO(3) Gyro Integration
# ---------------------------------------------------------------------------


def _interp_vec3(t_src: np.ndarray, v_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (N, 3) time series at timestamps ``t_query``."""
    out = np.empty((t_query.size, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(t_query, t_src, v_src[:, k])
    return out


def _estimate_time_offset_xcorr(
    t_a: np.ndarray,
    sig_a: np.ndarray,
    t_b: np.ndarray,
    sig_b: np.ndarray,
    max_offset_sec: float = 0.25,
    resample_hz: float = 200.0,
) -> float:
    """Estimate time offset ``dt`` maximizing normalized correlation of sig_a(t) with sig_b(t + dt)."""
    t_start = max(float(t_a[0]), float(t_b[0])) + max_offset_sec
    t_end = min(float(t_a[-1]), float(t_b[-1])) - max_offset_sec
    if t_end <= t_start + 0.5:
        return 0.0

    dt_grid = 1.0 / resample_hz
    t_grid = np.arange(t_start, t_end, dt_grid)
    sa = np.interp(t_grid, t_a, sig_a)
    sa = sa - np.mean(sa)
    sa_norm = float(np.linalg.norm(sa))
    if sa_norm < 1e-8:
        return 0.0

    lags = np.linspace(-max_offset_sec, max_offset_sec, int(2 * max_offset_sec * resample_hz) + 1)
    best_lag = 0.0
    best_corr = -np.inf
    for lag in lags:
        sb = np.interp(t_grid + lag, t_b, sig_b)
        sb = sb - np.mean(sb)
        denom = sa_norm * float(np.linalg.norm(sb))
        c = float(np.dot(sa, sb) / denom) if denom > 1e-12 else 0.0
        if c > best_corr:
            best_corr = c
            best_lag = float(lag)

    # Sub-sample refinement via bounded Brent search around best coarse lag
    def _neg_corr(lag: float) -> float:
        sb = np.interp(t_grid + lag, t_b, sig_b)
        sb = sb - np.mean(sb)
        denom = sa_norm * float(np.linalg.norm(sb))
        return -float(np.dot(sa, sb) / denom) if denom > 1e-12 else 0.0

    res = minimize_scalar(
        _neg_corr,
        bounds=(best_lag - 2.0 * dt_grid, best_lag + 2.0 * dt_grid),
        method="bounded",
    )
    return float(res.x)


def _kabsch_so3(vec_target: np.ndarray, vec_source: np.ndarray) -> np.ndarray:
    """Closed-form SO(3) rotation R minimizing sum ||vec_target_i - R @ vec_source_i||^2."""
    M = vec_source.T @ vec_target  # (3, 3)
    U, _, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return project_to_so3(R)


def _integrate_imu_rotation(
    imu_t: np.ndarray,
    imu_gyro: np.ndarray,
    t0: float,
    t1: float,
    gyro_bias: np.ndarray,
) -> np.ndarray:
    """Midpoint SO(3) integration of IMU gyroscope from ``t0`` to ``t1``."""
    i0 = int(np.searchsorted(imu_t, t0, side="right")) - 1
    i1 = int(np.searchsorted(imu_t, t1, side="left"))
    i0 = max(0, i0)
    i1 = min(imu_t.size - 1, i1)

    if i1 <= i0:
        w = _interp_vec3(imu_t, imu_gyro, np.array([0.5 * (t0 + t1)]))[0] - gyro_bias
        return so3_exp(w * (t1 - t0))

    # Build exact sub-interval timestamps [t0, ..., t1]
    inner_t = imu_t[i0 + 1 : i1]
    ts = np.concatenate([[t0], inner_t, [t1]])
    ws = _interp_vec3(imu_t, imu_gyro, ts) - gyro_bias[None, :]
    R = np.eye(3, dtype=np.float64)
    for k in range(ts.size - 1):
        dt = float(ts[k + 1] - ts[k])
        if dt <= 0.0:
            continue
        w_mid = 0.5 * (ws[k] + ws[k + 1])
        R = R @ so3_exp(w_mid * dt)
    return R


# ---------------------------------------------------------------------------
# 1. Multi-IMU Direct Calibration (VectorNav <-> Ouster IMU <-> Warthog IMU)
# ---------------------------------------------------------------------------


def calibrate_imu_to_imu(
    imu_a: ImuStream,
    imu_b: ImuStream,
    max_offset_sec: float = 0.25,
    min_omega_rads: float = 0.03,
) -> ImuImuResult:
    """Recover ``R_a_b``, time offset ``dt``, and gyro bias between two IMUs.

    Model: ``omega_A(t) = R_a_b @ (omega_B(t + dt) - bias_b)``.
    """
    t_a, w_a = imu_a.timestamps, imu_a.gyro
    t_b, w_b = imu_b.timestamps, imu_b.gyro
    if t_a.size < 20 or t_b.size < 20:
        raise ValueError("Both IMU streams must contain at least 20 samples.")

    # Step 1: Time offset via angular speed magnitude cross-correlation
    mag_a = np.linalg.norm(w_a - np.median(w_a, axis=0), axis=1)
    mag_b = np.linalg.norm(w_b - np.median(w_b, axis=0), axis=1)
    dt_init = _estimate_time_offset_xcorr(t_a, mag_a, t_b, mag_b, max_offset_sec=max_offset_sec)

    # Evaluate on overlapping active samples
    t_min = max(float(t_a[0]), float(t_b[0]) - dt_init) + 0.02
    t_max = min(float(t_a[-1]), float(t_b[-1]) - dt_init) - 0.02
    mask = (t_a >= t_min) & (t_a <= t_max)
    if np.count_nonzero(mask) < 20:
        raise RuntimeError("Insufficient temporal overlap between the two IMU streams.")

    t_eval = t_a[mask]
    wa_eval = w_a[mask]
    # Subsample if very dense to keep optimization brisk
    if t_eval.size > 4000:
        step = t_eval.size // 4000
        t_eval = t_eval[::step]
        wa_eval = wa_eval[::step]

    wb_init = _interp_vec3(t_b, w_b, t_eval + dt_init)
    init_rmse = float(np.sqrt(np.mean(np.sum((wa_eval - wb_init) ** 2, axis=1))))

    # Step 2: Closed-form Kabsch on active mean-centered angular velocities
    active = np.linalg.norm(wa_eval - np.mean(wa_eval, axis=0), axis=1) >= min_omega_rads
    if np.count_nonzero(active) < 15:
        active = np.ones(t_eval.size, dtype=bool)

    wa_c = wa_eval[active] - np.mean(wa_eval[active], axis=0)
    wb_c = wb_init[active] - np.mean(wb_init[active], axis=0)
    R_init = _kabsch_so3(wa_c, wb_c)
    b_init = np.mean(wb_init[active], axis=0) - R_init.T @ np.mean(wa_eval[active], axis=0)

    # Step 3: Joint Huber nonlinear least squares over [dphi(3), bias_b(3), dt(1)]
    # Use C^2 CubicSpline for w_b(t) so Jacobian wrt dt is smooth and exact
    # Ensure strictly increasing timestamps for spline construction
    keep_b = np.concatenate([[True], np.diff(t_b) > 1e-9])
    wb_spline = CubicSpline(t_b[keep_b], w_b[keep_b], axis=0)

    def _res(x: np.ndarray) -> np.ndarray:
        R = so3_exp(x[:3]) @ R_init
        b = x[3:6]
        dt = float(np.clip(x[6], -max_offset_sec, max_offset_sec))
        wb = wb_spline(t_eval + dt) - b[None, :]
        pred = wb @ R.T
        return (wa_eval - pred).ravel()

    x0 = np.concatenate([np.zeros(3), b_init, [dt_init]])
    opt = least_squares(_res, x0, loss="huber", f_scale=0.05, x_scale="jac", max_nfev=200)
    R_opt = project_to_so3(so3_exp(opt.x[:3]) @ R_init)
    b_opt = opt.x[3:6]
    dt_opt = float(np.clip(opt.x[6], -max_offset_sec, max_offset_sec))

    wb_fin = _interp_vec3(t_b, w_b, t_eval + dt_opt) - b_opt[None, :]
    fin_rmse = float(np.sqrt(np.mean(np.sum((wa_eval - wb_fin @ R_opt.T) ** 2, axis=1))))

    return ImuImuResult(
        R_a_b=R_opt,
        time_offset_sec=dt_opt,
        gyro_bias_diff=b_opt,
        initial_gyro_rmse_rads=init_rmse,
        final_gyro_rmse_rads=fin_rmse,
    )


# ---------------------------------------------------------------------------
# 2. IMU <-> LiDAR / Camera Hand-Eye + Time Offset + Lever Arm Calibration
# ---------------------------------------------------------------------------


def calibrate_imu_to_lidar(
    lidar_timestamps: np.ndarray,
    lidar_poses: np.ndarray,
    imu: ImuStream,
    T_lidar_imu_init: Optional[np.ndarray] = None,
    max_offset_sec: float = 0.25,
    min_rot_deg: float = 0.5,
    lever_arm_prior_weight: float = 0.05,
    gravity_mag: float = 9.80665,
) -> ImuLidarResult:
    """Recover ``T_lidar_imu``, time offset ``dt``, biases, and lever arm from poses + IMU.

    Args:
        lidar_timestamps: (M,) timestamps in seconds matching ``lidar_poses``.
        lidar_poses: (M, 4, 4) ``T_world_lidar`` trajectory poses (e.g. from ``poses.txt``).
        imu: ``ImuStream`` (e.g. VectorNav VN-300 or Ouster IMU).
        T_lidar_imu_init: optional 4x4 prior used for reporting delta and weakly-observable
            lever-arm axis regularization.
        max_offset_sec: search bound for time offset ``dt`` (``t_imu = t_lidar + dt``).
        min_rot_deg: minimum inter-frame rotation (deg) to include in hand-eye estimation.
    """
    t_L = np.asarray(lidar_timestamps, dtype=np.float64).ravel()
    poses = np.asarray(lidar_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] != t_L.size:
        raise ValueError("lidar_poses must have shape (M, 4, 4) matching lidar_timestamps.")
    if t_L.size < 10:
        raise ValueError("Need at least 10 LiDAR poses for IMU-LiDAR calibration.")

    # Inter-frame LiDAR relative rotations: dR_L = R_k^T @ R_{k+1}
    n_int = t_L.size - 1
    dt_L = np.diff(t_L)
    t_mid = 0.5 * (t_L[:-1] + t_L[1:])
    dR_L = np.empty((n_int, 3, 3), dtype=np.float64)
    rotvec_L = np.empty((n_int, 3), dtype=np.float64)
    omega_L = np.empty((n_int, 3), dtype=np.float64)
    for k in range(n_int):
        dR = poses[k, :3, :3].T @ poses[k + 1, :3, :3]
        rv = so3_log(dR)
        dR_L[k] = dR
        rotvec_L[k] = rv
        omega_L[k] = rv / max(float(dt_L[k]), 1e-6)

    # Step 1: Time offset via angular speed magnitude cross-correlation
    speed_L = np.linalg.norm(omega_L, axis=1)
    speed_I = np.linalg.norm(imu.gyro - np.median(imu.gyro, axis=0), axis=1)
    dt_init = _estimate_time_offset_xcorr(
        t_mid, speed_L, imu.timestamps, speed_I, max_offset_sec=max_offset_sec
    )

    # Select intervals inside IMU time span with sufficient rotational excitation
    t_i_min = float(imu.timestamps[0]) + max_offset_sec + 0.01
    t_i_max = float(imu.timestamps[-1]) - max_offset_sec - 0.01
    rot_deg = np.degrees(np.linalg.norm(rotvec_L, axis=1))
    valid_int = (
        (t_L[:-1] >= t_i_min)
        & (t_L[1:] <= t_i_max)
        & (dt_L > 1e-4)
        & (dt_L < 1.0)
        & (rot_deg >= min_rot_deg)
    )
    idxs = np.where(valid_int)[0]
    if idxs.size < 6:
        # Relax rotation threshold if trajectory is gentle
        valid_int = (t_L[:-1] >= t_i_min) & (t_L[1:] <= t_i_max) & (dt_L > 1e-4) & (dt_L < 1.0)
        idxs = np.where(valid_int)[0]
    if idxs.size < 4:
        raise RuntimeError("Insufficient overlapping LiDAR-IMU motion intervals.")

    # Step 2: Closed-form SO(3) hand-eye (Park-Martin / Kabsch)
    rotvec_I_init = np.empty((idxs.size, 3), dtype=np.float64)
    zero_b = np.zeros(3, dtype=np.float64)
    for j, k in enumerate(idxs):
        dR_I = _integrate_imu_rotation(
            imu.timestamps, imu.gyro, float(t_L[k]) + dt_init, float(t_L[k + 1]) + dt_init, zero_b
        )
        rotvec_I_init[j] = so3_log(dR_I)

    R_init_prior = (
        project_to_so3(T_lidar_imu_init[:3, :3]) if T_lidar_imu_init is not None else np.eye(3)
    )
    init_err_deg = float(
        np.degrees(
            np.sqrt(
                np.mean(
                    np.sum((rotvec_L[idxs] - rotvec_I_init @ R_init_prior.T) ** 2, axis=1)
                )
            )
        )
    )

    R_kabsch = _kabsch_so3(rotvec_L[idxs], rotvec_I_init)

    # Step 3: Joint Huber nonlinear least squares for (R_L_I, gyro_bias, dt)
    # Limit to <= 300 highest-excitation intervals for crisp runtime
    if idxs.size > 300:
        top = np.argsort(rot_deg[idxs])[::-1][:300]
        opt_idxs = np.sort(idxs[top])
    else:
        opt_idxs = idxs

    def _rot_residuals(x: np.ndarray) -> np.ndarray:
        R_li = so3_exp(x[:3]) @ R_kabsch
        bg = x[3:6]
        dt = float(np.clip(x[6], -max_offset_sec, max_offset_sec))
        res = np.empty((opt_idxs.size, 3), dtype=np.float64)
        for j, k in enumerate(opt_idxs):
            dR_I = _integrate_imu_rotation(
                imu.timestamps, imu.gyro, float(t_L[k]) + dt, float(t_L[k + 1]) + dt, bg
            )
            # Residual on SO(3): log(dR_L^T @ R_li @ dR_I @ R_li^T)
            R_err = dR_L[k].T @ R_li @ dR_I @ R_li.T
            res[j] = so3_log(R_err)
        return res.ravel()

    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dt_init], dtype=np.float64)
    opt = least_squares(_rot_residuals, x0, loss="huber", f_scale=0.02, x_scale="jac", max_nfev=120)
    R_opt = project_to_so3(so3_exp(opt.x[:3]) @ R_kabsch)
    bg_opt = opt.x[3:6]
    dt_opt = float(np.clip(opt.x[6], -max_offset_sec, max_offset_sec))

    fin_res = _rot_residuals(opt.x).reshape(-1, 3)
    fin_err_deg = float(np.degrees(np.sqrt(np.mean(np.sum(fin_res * fin_res, axis=1)))))

    # Step 4: Lever-arm translation t_lidar_imu & accel bias via rigid-body acceleration kinematics
    t_prior = (
        np.asarray(T_lidar_imu_init[:3, 3], dtype=np.float64).copy()
        if T_lidar_imu_init is not None
        else np.zeros(3, dtype=np.float64)
    )
    t_opt, ba_opt, svals, observable = _estimate_lever_arm(
        t_L=t_L,
        poses=poses,
        imu=imu,
        R_lidar_imu=R_opt,
        dt_sec=dt_opt,
        gyro_bias=bg_opt,
        t_prior=t_prior,
        prior_weight=lever_arm_prior_weight,
        gravity_mag=gravity_mag,
    )

    T_opt = make_se3(R_opt, t_opt)
    delta = se3_error(T_opt, T_lidar_imu_init) if T_lidar_imu_init is not None else None

    return ImuLidarResult(
        T_lidar_imu=T_opt,
        time_offset_sec=dt_opt,
        gyro_bias=bg_opt,
        accel_bias=ba_opt,
        initial_rot_rmse_deg=init_err_deg,
        final_rot_rmse_deg=fin_err_deg,
        lever_arm_singular_values=svals,
        lever_arm_observable=observable,
        num_intervals=int(opt_idxs.size),
        delta_from_init=delta,
    )


def _estimate_lever_arm(
    t_L: np.ndarray,
    poses: np.ndarray,
    imu: ImuStream,
    R_lidar_imu: np.ndarray,
    dt_sec: float,
    gyro_bias: np.ndarray,
    t_prior: np.ndarray,
    prior_weight: float = 0.05,
    gravity_mag: float = 9.80665,
) -> Tuple[np.ndarray, np.ndarray, List[float], bool]:
    """Estimate lever arm ``t_lidar_imu`` and ``accel_bias`` from rigid-body acceleration kinematics.

    Kinematics at IMU position p_I = p_L + R_WL @ t_L_I:
        a_I_specific = R_LI^T (R_WL^T (pdd_L - g_W) + ([alpha_L]_x + [omega_L]_x^2) t_L_I) + b_a
    =>  R_LI @ a_I - R_WL^T @ pdd_L = ([alpha_L]_x + [omega_L]_x^2) t_L_I + R_LI b_a - R_WL^T g_W
    We solve jointly for [t_L_I(3), b_a(3), g_W(3)] with gentle prior on t_L_I.
    """
    m = t_L.size
    if m < 9:
        return t_prior, np.zeros(3), [0.0, 0.0, 0.0], False

    dt_med = float(np.median(np.diff(t_L)))
    if dt_med <= 0.0:
        return t_prior, np.zeros(3), [0.0, 0.0, 0.0], False

    # Smooth positions with Savitzky-Golay filter to compute clean world linear acceleration pdd_L
    win = min(11, m if m % 2 == 1 else m - 1)
    win = max(5, win)
    pos_W = poses[:, :3, 3]
    pdd_W = np.zeros_like(pos_W)
    for axis in range(3):
        pdd_W[:, axis] = savgol_filter(pos_W[:, axis], window_length=win, polyorder=3, deriv=2, delta=dt_med)

    # Angular velocity and angular acceleration in LiDAR body frame from bias-corrected IMU gyro
    # (much cleaner than differentiating noisy LiDAR poses!)
    t_valid_mask = (t_L >= imu.timestamps[0] - dt_sec + 0.05) & (
        t_L <= imu.timestamps[-1] - dt_sec - 0.05
    )
    valid_ids = np.where(t_valid_mask)[0]
    if valid_ids.size < 9:
        return t_prior, np.zeros(3), [0.0, 0.0, 0.0], False
    # Exclude filter boundary artifacts
    margin = win // 2
    valid_ids = valid_ids[(valid_ids >= margin) & (valid_ids < m - margin)]
    if valid_ids.size < 6:
        return t_prior, np.zeros(3), [0.0, 0.0, 0.0], False

    w_I_all = _interp_vec3(imu.timestamps, imu.gyro, t_L + dt_sec) - gyro_bias[None, :]
    w_L_all = w_I_all @ R_lidar_imu.T
    alpha_L_all = np.zeros_like(w_L_all)
    for axis in range(3):
        alpha_L_all[:, axis] = savgol_filter(
            w_L_all[:, axis], window_length=win, polyorder=2, deriv=1, delta=dt_med
        )

    a_I_all = _interp_vec3(imu.timestamps, imu.accel, t_L + dt_sec)

    # Build linear system A @ [t_L_I(3), b_a_in_L(3), g_W(3)] = y
    rows_A = []
    rows_y = []
    rows_At = []  # just the lever-arm columns for observability SVD
    for k in valid_ids:
        R_WL = poses[k, :3, :3]
        w_k = w_L_all[k]
        a_k = alpha_L_all[k]
        K_k = skew(a_k) + skew(w_k) @ skew(w_k)  # (3, 3) multiplying t_L_I
        y_k = R_lidar_imu @ a_I_all[k] - R_WL.T @ pdd_W[k]
        row = np.hstack([K_k, np.eye(3), -R_WL.T])  # (3, 9)
        rows_A.append(row)
        rows_y.append(y_k)
        rows_At.append(K_k)

    A = np.vstack(rows_A)
    y = np.concatenate(rows_y)
    At = np.vstack(rows_At)
    svals = np.linalg.svd(At, compute_uv=False).tolist()
    observable = len(svals) == 3 and svals[2] > 2.0

    # Normal equations with Tikhonov prior on t_L_I (anchors unexcited axes to t_prior)
    # and mild prior on g_W ~ [0, 0, -g] or free gravity magnitude
    H = A.T @ A
    rhs = A.T @ y
    reg = float(prior_weight) * float(valid_ids.size)
    H[:3, :3] += reg * np.eye(3)
    rhs[:3] += reg * t_prior
    # Mild regularization on accel bias so it doesn't trade off with gravity when orientation is flat
    H[3:6, 3:6] += 1e-2 * float(valid_ids.size) * np.eye(3)

    sol = np.linalg.solve(H, rhs)
    t_est = sol[:3]
    ba_in_L = sol[3:6]
    ba_est = R_lidar_imu.T @ ba_in_L
    return t_est, ba_est, svals, observable
