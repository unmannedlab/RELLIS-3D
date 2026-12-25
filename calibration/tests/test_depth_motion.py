"""Tests for motion-corrected depth generation: trajectory, cloud motion, calibration file, bag reading."""

from __future__ import annotations

import bz2
from pathlib import Path
import struct

import numpy as np
import pytest
import yaml

from calibration.depth_pipeline import (
    bundle_sequence_key,
    load_depth_calibration,
    static_affine_from_bundle,
)
from calibration.geometry import invert_se3
from calibration.motion import GyroShapedTrajectory, SequenceMotion, load_pose_knots
from calibration.rosbag_reader import (
    decode_ros1_pointcloud2,
    iter_ros1_bag_small_topics,
    read_gyro_and_camera_stamps,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
NERIAN_YAML = REPO_ROOT / "utils" / "nerian_camera_info.yaml"
T_START = 1581624652.0  # Unix time of a RELLIS-3D drive: motion code must cope with such large values


def _rot_z(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros((len(yaw), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def _drive(t: np.ndarray, wiggle_hz: float = 0.5) -> np.ndarray:
    """T_world_sensor of a vehicle driving forward at 2 m/s while its heading swings."""
    t = np.atleast_1d(t)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = _rot_z(0.4 * t + 0.05 * np.sin(2 * np.pi * wiggle_hz * t))
    T[:, :3, 3] = np.stack([2.0 * t, 0.3 * np.sin(t), 0.02 * t], axis=1)
    return T


def _yaw_rate(t: np.ndarray, wiggle_hz: float = 0.5) -> np.ndarray:
    w = np.zeros((len(t), 3))
    w[:, 2] = 0.4 + 0.05 * 2 * np.pi * wiggle_hz * np.cos(2 * np.pi * wiggle_hz * t)
    return w


def _angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    tr = np.trace(np.swapaxes(Ra, 1, 2) @ Rb, axis1=1, axis2=2)
    return np.arccos(np.clip((tr - 1) / 2, -1, 1))


def test_gyro_shaped_trajectory_follows_gyro_between_poses() -> None:
    # heading swings at 3 Hz: ten poses a second cannot describe it, the gyro can
    knots = np.arange(0.0, 3.0001, 0.1)
    gyro_t = np.arange(-0.5, 3.5, 0.01)
    with_gyro = GyroShapedTrajectory(knots, _drive(knots, 3.0), gyro_t, _yaw_rate(gyro_t, 3.0))
    without = GyroShapedTrajectory(knots, _drive(knots, 3.0))

    np.testing.assert_allclose(with_gyro.pose(knots), _drive(knots, 3.0), atol=1e-9)
    np.testing.assert_allclose(without.pose(knots), _drive(knots, 3.0), atol=1e-9)

    t = np.linspace(0.3, 2.7, 400)
    truth = _drive(t, 3.0)
    err_gyro = _angle(with_gyro.pose(t)[:, :3, :3], truth[:, :3, :3])
    err_plain = _angle(without.pose(t)[:, :3, :3], truth[:, :3, :3])
    assert err_gyro.max() < 3e-4
    assert err_plain.max() > 10 * err_gyro.max()
    assert np.abs(with_gyro.pose(t)[:, :3, 3] - truth[:, :3, 3]).max() < 2e-3

    # before the first pose: straight line in position, gyro alone in rotation
    early = with_gyro.pose(np.array([-0.2]))[0]
    assert np.linalg.norm(early[:3, 3] - _drive(np.array([-0.2]), 3.0)[0, :3, 3]) < 0.02
    assert _angle(early[None, :3, :3], _drive(np.array([-0.2]), 3.0)[:, :3, :3])[0] < 2e-3


def test_move_cloud_and_frame_correction_remove_vehicle_motion() -> None:
    knots = np.arange(0.0, 3.0001, 0.1)
    gyro_t = np.arange(-0.5, 3.5, 0.01)
    late_ms = -1.5  # camera stamps are 1.5 ms early: true time = stamp + 1.5 ms
    basler_stamps = T_START + np.array([1.2031234, 1.3031234, 1.4031234])
    motion = SequenceMotion(
        T_START + knots,
        _drive(knots),
        T_os1_left=np.eye(4),
        T_os1_pylon=np.eye(4),
        nerian_late_s=late_ms * 1e-3,
        pylon_late_s=late_ms * 1e-3,
        gyro_times=T_START + gyro_t,
        gyro_os1=_yaw_rate(gyro_t),
        basler_stamps=basler_stamps,
    )

    # a sweep of 100 ms starting at 1.25 s over points that stand still in the world
    rng = np.random.default_rng(7)
    n = 600
    world = np.column_stack(
        [rng.uniform(-30, 30, n), rng.uniform(-30, 30, n), rng.uniform(-1, 3, n)]
    )
    world = world[np.linalg.norm(world[:, :2] - [2.5, 0.3], axis=1) > 4.0]
    t_pt = np.sort(rng.uniform(0.0, 0.1, len(world)))
    sweep = _drive(1.25 + t_pt)
    measured = np.einsum("nji,nj->ni", sweep[:, :3, :3], world - sweep[:, :3, 3])
    cloud = np.column_stack([measured, np.ones(len(world)), t_pt])
    cloud[0, :3] = 0.0  # an empty return stays where it is

    nerian_stamp = T_START + 1.28
    t_stereo = motion.stereo_time(nerian_stamp)
    assert abs(t_stereo - (nerian_stamp + 0.0015)) < 1e-6
    ref = _drive(np.array([t_stereo - T_START]))[0]
    expected = (world - ref[:3, 3]) @ ref[:3, :3]

    moved, mask = motion.move_cloud(cloud, T_START + 1.25, t_stereo)
    assert not mask[0] and mask[1:].all()
    assert np.array_equal(moved[0], cloud[0])
    assert np.array_equal(moved[:, 3:], cloud[:, 3:])
    err_after = np.linalg.norm(moved[1:, :3] - expected[1:], axis=1)
    err_before = np.linalg.norm(cloud[1:, :3] - expected[1:], axis=1)
    assert err_after.max() < 2e-3
    assert np.median(err_before) > 0.03

    # the Basler frame named ..._303 was stamped at 1.3031234 and exposed 1.5 ms after its stamp
    t_basler, name_err = motion.basler_time(T_START + 1.303)
    assert abs(t_basler - (T_START + 1.3031234 + 0.0015)) < 1e-6
    assert abs(name_err - 0.0001234) < 1e-6
    # no stamp near the name: the name itself is used
    t_far, far_err = motion.basler_time(T_START + 2.0)
    assert abs(t_far - (T_START + 2.0015)) < 1e-6 and far_err == 0.0

    points, T_pl, meta = motion.correct_frame(T_START + 1.303, nerian_stamp, T_START + 1.25, cloud)
    np.testing.assert_allclose(points, moved)
    truth_pl = invert_se3(_drive(np.array([t_basler - T_START]))[0]) @ ref
    assert np.abs(T_pl[:3, 3] - truth_pl[:3, 3]).max() < 1e-3
    assert _angle(T_pl[None, :3, :3], truth_pl[None, :3, :3])[0] < 2e-4
    assert abs(meta["basler_minus_stereo_ms"] - 23.12) < 0.02
    assert abs(meta["rig_move_cm"] - 4.6) < 0.3
    assert meta["stamp_minus_name_ms"] == pytest.approx(0.1234, abs=2e-3)

    # a frame without a cloud still gets its Basler transform
    none_pts, T_pl2, _ = motion.correct_frame(T_START + 1.303, nerian_stamp, None, None)
    assert none_pts is None
    np.testing.assert_allclose(T_pl2, T_pl)

    with pytest.raises(ValueError):
        motion.correct_frame(T_START + 1.303, nerian_stamp, T_START + 1.25, cloud[:, :4])


def test_load_pose_knots_drops_placeholder_rows(tmp_path: Path) -> None:
    t = T_START + np.arange(0.0, 1.0001, 0.1)
    poses = _drive(t - T_START)
    poses[1] = poses[0]  # two scans before the trajectory starts hold the first pose
    poses[2] = poses[0]
    np.savetxt(tmp_path / "poses.txt", poses[:, :3, :].reshape(len(t), 12), fmt="%.8f")
    np.savetxt(tmp_path / "times.txt", t, fmt="%.6f")
    kt, kT = load_pose_knots(tmp_path / "poses.txt", tmp_path / "times.txt")
    assert len(kt) == len(t) - 3
    np.testing.assert_allclose(kt, t[3:], atol=1e-6)
    np.testing.assert_allclose(kT, poses[3:], atol=1e-7)

    np.savetxt(tmp_path / "short_times.txt", t[:-1], fmt="%.6f")
    with pytest.raises(ValueError):
        load_pose_knots(tmp_path / "poses.txt", tmp_path / "short_times.txt")


def _write_bundle(path: Path, with_extras: bool = True) -> dict:
    def T(yaw_deg: float, xyz) -> list:
        M = np.eye(4)
        M[:3, :3] = _rot_z(np.radians([yaw_deg]))[0]
        M[:3, 3] = xyz
        return M.tolist()

    bundle = {
        "version": "test-release",
        "transforms_T_anchor_sensor": {
            "nerian_left": T(1.0, [-0.19, -0.14, -0.30]),
            "pylon_camera": T(2.0, [-0.25, 0.05, -0.24]),
            "os1_imu": T(180.0, [0.0, 0.0, 0.0]),
        },
    }
    if with_extras:
        bundle["transforms_T_anchor_sensor_by_sequence"] = {
            "00000": {"pylon_camera": T(2.1, [-0.25, 0.05, -0.24])},
            "00001": {"pylon_camera": T(1.9, [-0.25, 0.05, -0.24])},
        }
        bundle["cameras"] = {
            "pylon_camera": {
                "width": 1920,
                "height": 1200,
                "K": [[2825.0, 0.0, 908.0], [0.0, 2822.0, 633.0], [0.0, 0.0, 1.0]],
                "dist": [-0.11, -0.06, 0.0005, -0.003, 0.0],
            }
        }
        bundle["stereo"] = {
            "static_rig_disparity_affine": {"model": "bridgedepth", "scale": 0.94, "bias_px": 2.1}
        }
        bundle["clock"] = {"stamp_late_ms": {"nerian": -1.5, "pylon_camera": -1.5}}
        bundle["camera_update"] = {
            "sequence_bags": {"00000": "20200213_trail_2", "00001": "20200213_trail_1"}
        }
    path.write_text(yaml.safe_dump(bundle), encoding="utf-8")
    return bundle


def test_calibration_file_per_sequence_transform_lens_and_constants(tmp_path: Path) -> None:
    bundle_yaml = tmp_path / "calib_test.yaml"
    bundle = _write_bundle(bundle_yaml)
    tfs = bundle["transforms_T_anchor_sensor"]
    per_seq = bundle["transforms_T_anchor_sensor_by_sequence"]

    # the transform of the sequence, and the lens stored in the file
    cal = load_depth_calibration(NERIAN_YAML, bundle_yaml, sequence="00001")
    np.testing.assert_allclose(
        cal.T_pylon_os1, invert_se3(np.array(per_seq["00001"]["pylon_camera"])), atol=1e-12
    )
    np.testing.assert_allclose(
        cal.T_pylon_left,
        invert_se3(np.array(per_seq["00001"]["pylon_camera"])) @ np.array(tfs["nerian_left"]),
        atol=1e-12,
    )
    assert cal.version == "test-release" and cal.sequence == "00001"
    assert cal.basler_cam.fx == 2825.0 and cal.basler_cam.cy == 633.0
    assert cal.basler_cam.width == 1920 and cal.basler_cam.height == 1200

    # without a sequence the common transform is used, with a warning
    with pytest.warns(UserWarning, match="per sequence"):
        common = load_depth_calibration(NERIAN_YAML, bundle_yaml)
    np.testing.assert_allclose(
        common.T_pylon_os1, invert_se3(np.array(tfs["pylon_camera"])), atol=1e-12
    )
    assert common.sequence is None

    # sequence found from its ID or from the bag it was cut from
    assert bundle_sequence_key(bundle, "00000") == "00000"
    assert bundle_sequence_key(bundle, "20200213_trail_1") == "00001"
    assert bundle_sequence_key(bundle, "", "/data/bags/20200213_trail_2.bag") == "00000"
    assert bundle_sequence_key(bundle, "00009", "/data/bags/other.bag") is None

    assert static_affine_from_bundle(bundle_yaml, "BridgeDepth") == (0.94, 2.1)
    assert static_affine_from_bundle(bundle_yaml, "sgbm") is None

    # a file of 12/22/2026 has neither: one transform, no lens, no constants, no warning
    old_yaml = tmp_path / "calibration_bundle.yaml"
    old = _write_bundle(old_yaml, with_extras=False)
    assert bundle_sequence_key(old, "00000", "/data/bags/20200213_trail_2.bag") is None
    assert static_affine_from_bundle(old_yaml, "bridgedepth") is None
    with pytest.raises(ValueError, match="cameras.pylon_camera"):
        load_depth_calibration(NERIAN_YAML, old_yaml)
    lens_yaml = tmp_path / "pylon_camera_info.yaml"
    lens_yaml.write_text(
        yaml.safe_dump(
            {
                "image_width": 1920,
                "image_height": 1200,
                "camera_matrix": {"data": [2795.0, 0.0, 880.0, 0.0, 2788.0, 626.0, 0.0, 0.0, 1.0]},
                "distortion_coefficients": {"data": [-0.12, -0.07, 0.0, 0.0, 0.2]},
            }
        ),
        encoding="utf-8",
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = load_depth_calibration(NERIAN_YAML, old_yaml, lens_yaml, sequence="00000")
    assert plain.basler_cam.fx == 2795.0 and plain.sequence is None

    # the motion model picks the same per-sequence transform and the clock offsets
    t = T_START + np.arange(0.0, 1.0001, 0.1)
    np.savetxt(tmp_path / "poses.txt", _drive(t - T_START)[:, :3, :].reshape(len(t), 12))
    np.savetxt(tmp_path / "times.txt", t, fmt="%.6f")
    gyro_t = T_START + np.arange(-0.5, 1.5, 0.01)
    # the IMU is mounted turned 180 deg about z: its z rate equals the Ouster's
    motion = SequenceMotion.from_files(
        bundle_yaml,
        tmp_path / "poses.txt",
        tmp_path / "times.txt",
        sequence="00001",
        gyro_times=gyro_t,
        gyro_imu=_yaw_rate(gyro_t - T_START),
        gyro_bias=None,
    )
    np.testing.assert_allclose(motion.T_pylon_os1, cal.T_pylon_os1, atol=1e-12)
    assert motion.nerian_late_s == -0.0015 and motion.pylon_late_s == -0.0015
    assert motion.traj.has_gyro
    with pytest.warns(UserWarning, match="clock"):
        no_clock = SequenceMotion.from_files(old_yaml, tmp_path / "poses.txt", tmp_path / "times.txt")
    assert no_clock.nerian_late_s == 0.0 and not no_clock.traj.has_gyro


# ---------------------------------------------------------------------------
# Bag reading: per-point time of a cloud, small topics through the message index
# ---------------------------------------------------------------------------


def _ros_header(seq: int, stamp: float, frame_id: bytes) -> bytes:
    sec = int(stamp)
    nsec = int(round((stamp - sec) * 1e9))
    return struct.pack("<III", seq, sec, nsec) + struct.pack("<I", len(frame_id)) + frame_id


def _imu_msg(stamp: float, gyro) -> bytes:
    return (
        _ros_header(1, stamp, b"os1_imu")
        + struct.pack("<4d", 0, 0, 0, 1)
        + bytes(72)
        + struct.pack("<3d", *gyro)
        + bytes(72)
        + struct.pack("<3d", 0, 0, 9.8)
        + bytes(72)
    )


def test_pointcloud_per_point_time() -> None:
    # Ouster layout: x y z (float32), intensity (float32), t (uint32 ns), padded to 24 bytes
    pts = np.array(
        [[1.0, 2.0, 3.0, 10.0], [np.nan, 0.0, 0.0, 0.0], [-4.0, 5.0, -6.0, 20.0]], dtype=np.float32
    )
    t_ns = np.array([0, 50_000_000, 99_000_000], dtype=np.uint32)
    rows = b"".join(
        pts[i].tobytes() + struct.pack("<I", int(t_ns[i])) + bytes(4) for i in range(3)
    )

    def field(name: bytes, offset: int, datatype: int) -> bytes:
        return struct.pack("<I", len(name)) + name + struct.pack("<IBI", offset, datatype, 1)

    fields = [(b"x", 0, 7), (b"y", 4, 7), (b"z", 8, 7), (b"intensity", 12, 7), (b"t", 16, 6)]
    raw = (
        _ros_header(1, 1000.5, b"os1_lidar")
        + struct.pack("<II", 1, 3)
        + struct.pack("<I", len(fields))
        + b"".join(field(*f) for f in fields)
        + struct.pack("<B", 0)
        + struct.pack("<II", 24, 72)
        + struct.pack("<I", len(rows))
        + rows
        + struct.pack("<B", 1)
    )

    plain = decode_ros1_pointcloud2(raw)["points"]
    assert plain.dtype == np.float32 and plain.shape == (2, 4)
    timed = decode_ros1_pointcloud2(raw, with_time=True)["points"]
    assert timed.dtype == np.float64 and timed.shape == (2, 5)
    np.testing.assert_array_equal(timed[:, :4], plain.astype(np.float64))
    np.testing.assert_allclose(timed[:, 4], [0.0, 0.099], atol=1e-12)

    no_time = raw.replace(b"\x01\x00\x00\x00t", b"\x01\x00\x00\x00q")
    with pytest.raises(ValueError, match="per-point time"):
        decode_ros1_pointcloud2(no_time, with_time=True)


def _pack_fields(kv: dict) -> bytes:
    out = []
    for k, v in kv.items():
        entry = k.encode("ascii") + b"=" + v
        out.append(struct.pack("<I", len(entry)) + entry)
    return b"".join(out)


def _pack_record(header_kv: dict, data: bytes) -> bytes:
    h = _pack_fields(header_kv)
    return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data


def _stamp(t: float) -> bytes:
    sec = int(t)
    return struct.pack("<II", sec, int(round((t - sec) * 1e9)))


def test_small_topic_reader_and_gyro_camera_stamps(tmp_path: Path) -> None:
    topics = {
        0: (b"/nerian/left/image_raw", b"sensor_msgs/Image"),
        1: (b"/os1_cloud_node/imu", b"sensor_msgs/Imu"),
        2: (b"/pylon_camera_node/camera_info", b"sensor_msgs/CameraInfo"),
    }
    conn_recs = {
        cid: _pack_record(
            {"op": b"\x07", "conn": struct.pack("<I", cid), "topic": topic},
            _pack_fields({"topic": topic, "type": mtype}),
        )
        for cid, (topic, mtype) in topics.items()
    }

    magic = b"#ROSBAG V2.0\n"
    buf = bytearray(magic)
    hdr_pos = len(buf)

    def bag_header(index_pos: int) -> bytes:
        return _pack_record(
            {
                "op": b"\x03",
                "index_pos": struct.pack("<Q", index_pos),
                "conn_count": struct.pack("<I", len(topics)),
                "chunk_count": struct.pack("<I", 3),
            },
            b"\x20" * 128,
        )

    buf.extend(bag_header(0))

    # three chunks of one second each: a large image and ten IMU messages, one camera info
    # the second chunk is compressed, the third holds its IMU messages out of order
    chunk_infos = []
    expected_gyro = {}
    expected_cam = []
    for c, base in enumerate((100.0, 101.0, 102.0)):
        body = bytearray()
        offsets = {0: [], 1: [], 2: []}

        def add(cid: int, recv: float, payload: bytes) -> None:
            offsets[cid].append((recv, len(body)))
            body.extend(
                _pack_record(
                    {"op": b"\x02", "conn": struct.pack("<I", cid), "time": _stamp(recv)}, payload
                )
            )

        for cid in topics:
            body.extend(conn_recs[cid])
        add(0, base + 0.05, _ros_header(1, base, b"left") + bytes(200_000))
        imu_times = [base + 0.1 * k for k in range(10)]
        if c == 2:
            imu_times = imu_times[::-1]
        for t in imu_times:
            gyro = (0.01 * t, -0.02 * t, 0.03 * t)
            expected_gyro[round(t, 6)] = gyro
            add(1, t + 0.002, _imu_msg(t, gyro))
        add(2, base + 0.31, _ros_header(1, base + 0.3004, b"pylon") + bytes(300))
        expected_cam.append(base + 0.3004)

        cpos = len(buf)
        compressed = c == 1
        data = bz2.compress(bytes(body)) if compressed else bytes(body)
        buf.extend(
            _pack_record(
                {
                    "op": b"\x05",
                    "compression": b"bz2" if compressed else b"none",
                    "size": struct.pack("<I", len(body)),
                },
                data,
            )
        )
        for cid, entries in offsets.items():
            buf.extend(
                _pack_record(
                    {
                        "op": b"\x04",
                        "ver": struct.pack("<I", 1),
                        "conn": struct.pack("<I", cid),
                        "count": struct.pack("<I", len(entries)),
                    },
                    b"".join(_stamp(recv) + struct.pack("<I", off) for recv, off in entries),
                )
            )
        chunk_infos.append((cpos, base, base + 1.0, {cid: len(e) for cid, e in offsets.items()}))

    index_pos = len(buf)
    for cid in topics:
        buf.extend(conn_recs[cid])
    for cpos, t_lo, t_hi, counts in chunk_infos:
        buf.extend(
            _pack_record(
                {
                    "op": b"\x06",
                    "ver": struct.pack("<I", 1),
                    "chunk_pos": struct.pack("<Q", cpos),
                    "start_time": _stamp(t_lo),
                    "end_time": _stamp(t_hi),
                    "count": struct.pack("<I", len(counts)),
                },
                b"".join(struct.pack("<II", cid, n) for cid, n in counts.items()),
            )
        )
    real_hdr = bag_header(index_pos)
    buf[hdr_pos : hdr_pos + len(real_hdr)] = real_hdr
    bag_path = tmp_path / "small_topics.bag"
    bag_path.write_bytes(bytes(buf))

    msgs = list(iter_ros1_bag_small_topics(bag_path, topics=["/os1_cloud_node/imu"]))
    assert len(msgs) == 30 and {m.topic for m in msgs} == {"/os1_cloud_node/imu"}
    assert all(len(m.raw) < 400 for m in msgs)

    aux = read_gyro_and_camera_stamps(bag_path)
    assert aux["gyro_times"].shape == (30,) and aux["gyro"].shape == (30, 3)
    assert np.all(np.diff(aux["gyro_times"]) > 0)
    for t, w in zip(aux["gyro_times"], aux["gyro"]):
        np.testing.assert_allclose(w, expected_gyro[round(float(t), 6)], rtol=1e-12)
    np.testing.assert_allclose(aux["camera_stamps"], expected_cam, atol=1e-6)

    # only the chunks around the wanted time are touched
    part = read_gyro_and_camera_stamps(bag_path, time_windows=[(101.2, 101.8)])
    assert part["gyro_times"].shape == (10,)
    assert part["gyro_times"].min() >= 101.0 and part["gyro_times"].max() < 102.0
    np.testing.assert_allclose(part["camera_stamps"], [101.3004], atol=1e-6)
