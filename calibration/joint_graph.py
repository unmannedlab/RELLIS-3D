"""Multi-sensor SE(3) pose-graph optimizer for globally consistent RELLIS-3D calibration.

Enforces cycle/loop-closure consistency across all sensor pairs simultaneously, e.g.:
    * T_cam_os1 @ T_os1_vel  ==  T_cam_vel
    * T_right_left @ T_left_os1  ==  T_right_os1
    * T_os1_os1imu @ T_os1imu_vn300  ==  T_os1_vn300
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import least_squares
import yaml

from .geometry import (
    export_urdf_sensor_snippet,
    invert_se3,
    perturb_right,
    se3_error,
    se3_log,
    se3_to_summary,
)


PathLike = Union[str, Path]


@dataclass
class CalibrationEdge:
    """Pairwise extrinsic constraint: T_parent_child maps points from child -> parent."""

    parent: str
    child: str
    T_parent_child: np.ndarray
    sigma_trans_m: float = 0.02
    sigma_rot_deg: float = 0.25


@dataclass
class PoseGraphResult:
    """Globally consistent sensor poses relative to the anchor frame (default: os1_lidar)."""

    anchor: str
    T_anchor_sensor: Dict[str, np.ndarray]  # sensor_name -> T_anchor_sensor (4x4)
    initial_max_rot_resid_deg: float
    final_max_rot_resid_deg: float
    initial_max_trans_resid_m: float
    final_max_trans_resid_m: float
    edge_residuals: List[Dict[str, object]]

    def get_relative(self, dst: str, src: str) -> np.ndarray:
        """Return globally consistent ``T_dst_src`` mapping points from ``src`` -> ``dst``."""
        T_a_dst = self.T_anchor_sensor[dst]
        T_a_src = self.T_anchor_sensor[src]
        return invert_se3(T_a_dst) @ T_a_src

    def summary(self) -> Dict[str, object]:
        return {
            "anchor": self.anchor,
            "sensors": {k: se3_to_summary(v) for k, v in self.T_anchor_sensor.items()},
            "initial_max_rot_resid_deg": round(self.initial_max_rot_resid_deg, 4),
            "final_max_rot_resid_deg": round(self.final_max_rot_resid_deg, 4),
            "initial_max_trans_resid_m": round(self.initial_max_trans_resid_m, 5),
            "final_max_trans_resid_m": round(self.final_max_trans_resid_m, 5),
            "edge_residuals": self.edge_residuals,
        }

    def save_bundle(self, yaml_path: PathLike, urdf_path: Optional[PathLike] = None) -> None:
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "anchor": self.anchor,
            "summary": self.summary(),
            "transforms_T_anchor_sensor": {
                k: v.tolist() for k, v in self.T_anchor_sensor.items()
            },
        }
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)

        if urdf_path is not None:
            joints = {
                (self.anchor, k): v
                for k, v in self.T_anchor_sensor.items()
                if k != self.anchor
            }
            Path(urdf_path).parent.mkdir(parents=True, exist_ok=True)
            with open(urdf_path, "w", encoding="utf-8") as f:
                f.write(export_urdf_sensor_snippet(joints))


def optimize_calibration_graph(
    edges: List[CalibrationEdge],
    anchor: str = "os1_lidar",
) -> PoseGraphResult:
    """Solve globally consistent sensor poses from pairwise extrinsic measurements."""
    if not edges:
        raise ValueError("At least one calibration edge is required.")

    # Build adjacency graph for BFS spanning-tree initialization
    adj: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for e in edges:
        T_pc = np.asarray(e.T_parent_child, dtype=np.float64)
        adj.setdefault(e.parent, []).append((e.child, T_pc))
        adj.setdefault(e.child, []).append((e.parent, invert_se3(T_pc)))

    if anchor not in adj:
        anchor = edges[0].parent

    T_init: Dict[str, np.ndarray] = {anchor: np.eye(4, dtype=np.float64)}
    q = deque([anchor])
    while q:
        u = q.popleft()
        for v, T_uv in adj.get(u, []):
            if v not in T_init:
                T_init[v] = T_init[u] @ T_uv
                q.append(v)

    missing = set(adj.keys()) - set(T_init.keys())
    if missing:
        raise ValueError(f"Calibration graph is disconnected; unreachable sensors: {sorted(missing)}")

    free_nodes = sorted(k for k in T_init.keys() if k != anchor)
    node_idx = {name: i for i, name in enumerate(free_nodes)}

    def _unpack_poses(x: np.ndarray) -> Dict[str, np.ndarray]:
        poses = {anchor: np.eye(4, dtype=np.float64)}
        for name, i in node_idx.items():
            poses[name] = perturb_right(T_init[name], x[6 * i : 6 * i + 6])
        return poses

    def _edge_stats(poses: Dict[str, np.ndarray]) -> Tuple[float, float, List[Dict[str, object]]]:
        max_r, max_t = 0.0, 0.0
        rows = []
        for e in edges:
            T_pred = invert_se3(poses[e.parent]) @ poses[e.child]
            err = se3_error(T_pred, e.T_parent_child)
            max_r = max(max_r, float(err["rot_err_deg"]))
            max_t = max(max_t, float(err["trans_err_m"]))
            rows.append(
                {
                    "edge": f"{e.parent}->{e.child}",
                    "rot_err_deg": round(float(err["rot_err_deg"]), 4),
                    "trans_err_m": round(float(err["trans_err_m"]), 5),
                }
            )
        return max_r, max_t, rows

    init_max_r, init_max_t, _ = _edge_stats(T_init)

    def _residual(x: np.ndarray) -> np.ndarray:
        poses = _unpack_poses(x)
        res = np.empty(6 * len(edges), dtype=np.float64)
        for idx, e in enumerate(edges):
            T_pred = invert_se3(poses[e.parent]) @ poses[e.child]
            T_err = invert_se3(e.T_parent_child) @ T_pred
            xi = se3_log(T_err)
            wt = 1.0 / max(e.sigma_trans_m, 1e-6)
            wr = 1.0 / max(np.radians(e.sigma_rot_deg), 1e-6)
            res[6 * idx : 6 * idx + 3] = xi[:3] * wt
            res[6 * idx + 3 : 6 * idx + 6] = xi[3:] * wr
        return res

    if free_nodes and len(edges) > len(free_nodes):
        x0 = np.zeros(6 * len(free_nodes), dtype=np.float64)
        opt = least_squares(_residual, x0, method="lm", max_nfev=300)
        T_opt = _unpack_poses(opt.x)
    else:
        T_opt = T_init

    fin_max_r, fin_max_t, edge_rows = _edge_stats(T_opt)
    return PoseGraphResult(
        anchor=anchor,
        T_anchor_sensor=T_opt,
        initial_max_rot_resid_deg=init_max_r,
        final_max_rot_resid_deg=fin_max_r,
        initial_max_trans_resid_m=init_max_t,
        final_max_trans_resid_m=fin_max_t,
        edge_residuals=edge_rows,
    )
