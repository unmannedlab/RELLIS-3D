"""ROS 1 bag reader and extractor for RELLIS-3D multi-sensor data.

Uses ``rosbags`` or ROS1 ``rosbag`` when installed, and includes a zero-dependency
pure-Python ROS 1 Bag v2.0 fallback parser for uncompressed and bz2-compressed
bags covering the standard RELLIS-3D sensor topics:
    * /os1_cloud_node/points          (sensor_msgs/PointCloud2)
    * /velodyne_points                (sensor_msgs/PointCloud2)
    * /pylon_camera_node/image_raw    (sensor_msgs/Image)
    * /pylon_camera_node/camera_info  (sensor_msgs/CameraInfo)
    * /nerian/left/image_raw          (sensor_msgs/Image)
    * /nerian/right/image_raw         (sensor_msgs/Image)
    * /nerian/left/camera_info        (sensor_msgs/CameraInfo)
    * /nerian/right/camera_info       (sensor_msgs/CameraInfo)
    * /vectornav/IMU                  (sensor_msgs/Imu)
    * /os1_cloud_node/imu             (sensor_msgs/Imu)
    * /imu/data_raw                   (sensor_msgs/Imu)
    * /tf_static                      (tf2_msgs/TFMessage)
"""

from __future__ import annotations

import bz2
import csv
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import yaml

from .geometry import se3_from_quat_t


PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Pure-Python ROS 1 binary deserializers for core sensor_msgs / tf2_msgs
# ---------------------------------------------------------------------------


class _Buf:
    """Little-endian binary reader for ROS 1 serialized messages."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read_fmt(self, fmt: str) -> Tuple[Any, ...]:
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return vals

    def read_u8(self) -> int:
        return self.read_fmt("<B")[0]

    def read_u32(self) -> int:
        return self.read_fmt("<I")[0]

    def read_i32(self) -> int:
        return self.read_fmt("<i")[0]

    def read_f64(self) -> float:
        return self.read_fmt("<d")[0]

    def read_str(self) -> str:
        n = self.read_u32()
        s = self.data[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def read_bytes(self) -> bytes:
        n = self.read_u32()
        b = self.data[self.pos : self.pos + n]
        self.pos += n
        return b

    def read_header(self) -> Tuple[int, float, str]:
        seq, secs, nsecs = self.read_fmt("<III")
        frame_id = self.read_str()
        return seq, float(secs) + float(nsecs) * 1e-9, frame_id


def decode_ros1_imu(raw: bytes) -> Dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    ox, oy, oz, ow = buf.read_fmt("<4d")
    buf.pos += 9 * 8  # orientation_covariance
    wx, wy, wz = buf.read_fmt("<3d")
    buf.pos += 9 * 8  # angular_velocity_covariance
    ax, ay, az = buf.read_fmt("<3d")
    return {
        "stamp": stamp,
        "frame_id": frame_id,
        "quat_xyzw": (ox, oy, oz, ow),
        "gyro": (wx, wy, wz),
        "accel": (ax, ay, az),
    }


def decode_ros1_camera_info(raw: bytes) -> Dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    height, width = buf.read_fmt("<II")
    distortion_model = buf.read_str()
    d_len = buf.read_u32()
    D = list(buf.read_fmt(f"<{d_len}d"))
    K = list(buf.read_fmt("<9d"))
    R = list(buf.read_fmt("<9d"))
    P = list(buf.read_fmt("<12d"))
    return {
        "stamp": stamp,
        "frame_id": frame_id,
        "width": width,
        "height": height,
        "distortion_model": distortion_model,
        "D": D,
        "K": K,
        "R": R,
        "P": P,
    }


def decode_ros1_image(raw: bytes) -> Dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    height, width = buf.read_fmt("<II")
    encoding = buf.read_str()
    is_bigendian = buf.read_u8()
    step = buf.read_u32()
    img_bytes = buf.read_bytes()
    img = _image_bytes_to_bgr(img_bytes, width, height, encoding, step, bool(is_bigendian))
    return {"stamp": stamp, "frame_id": frame_id, "encoding": encoding, "image": img}


def _image_bytes_to_bgr(
    data: bytes,
    width: int,
    height: int,
    encoding: str,
    step: int,
    is_bigendian: bool = False,
) -> np.ndarray:
    enc = encoding.lower()
    if enc in ("bgr8", "rgb8"):
        arr = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, : width * 3]
        arr = arr.reshape(height, width, 3)
        return arr[:, :, ::-1].copy() if enc == "rgb8" else arr.copy()
    if enc in ("bgra8", "rgba8"):
        arr = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, : width * 4]
        arr = arr.reshape(height, width, 4)
        return arr[:, :, [2, 1, 0]].copy() if enc == "rgba8" else arr[:, :, :3].copy()
    if enc in ("mono8", "8uc1"):
        arr = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, :width]
        return arr.copy()
    if enc.startswith("bayer_"):
        arr = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, :width]
        bayer_map = {
            "bayer_rggb8": cv2.COLOR_BAYER_BG2BGR,
            "bayer_bggr8": cv2.COLOR_BAYER_RG2BGR,
            "bayer_gbrg8": cv2.COLOR_BAYER_GR2BGR,
            "bayer_grbg8": cv2.COLOR_BAYER_GB2BGR,
        }
        code = bayer_map.get(enc, cv2.COLOR_BAYER_BG2BGR)
        return cv2.cvtColor(arr, code)
    if enc in ("mono16", "16uc1"):
        dt = ">u2" if is_bigendian else "<u2"
        arr = np.frombuffer(data, dtype=dt).reshape(height, width)
        return (arr >> 8).astype(np.uint8)
    raise ValueError(f"Unsupported ROS image encoding: {encoding}")


_PC2_DTYPE = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def decode_ros1_pointcloud2(raw: bytes, with_time: bool = False) -> Dict[str, Any]:
    """Decode a ``sensor_msgs/PointCloud2`` into ``points`` (N x 4 float32: x, y, z, intensity).

    With ``with_time`` the points are N x 5 float64 and the fifth column is the time of each
    point in seconds after the header stamp (field ``t`` of Ouster clouds, in nanoseconds).
    """
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    height, width = buf.read_fmt("<II")
    n_fields = buf.read_u32()
    fields = {}
    for _ in range(n_fields):
        name = buf.read_str()
        offset, datatype, count = buf.read_fmt("<IBI")
        fields[name] = (offset, datatype, count)
    is_bigendian = bool(buf.read_u8())
    point_step, row_step = buf.read_fmt("<II")
    cloud_bytes = buf.read_bytes()
    n_pts = height * width
    endian = ">" if is_bigendian else "<"
    pts = np.zeros((n_pts, 4), dtype=np.float32)

    if n_pts > 0 and len(cloud_bytes) >= n_pts * point_step:
        raw_u8 = np.frombuffer(cloud_bytes[: n_pts * point_step], dtype=np.uint8).reshape(
            n_pts, point_step
        )
        for col, fname in enumerate(("x", "y", "z")):
            if fname in fields:
                off, dt_id, _ = fields[fname]
                dt = np.dtype(_PC2_DTYPE[dt_id]).newbyteorder(endian)
                pts[:, col] = raw_u8[:, off : off + dt.itemsize].view(dt).ravel().astype(np.float32)
        for inten_name in ("intensity", "reflectivity", "i"):
            if inten_name in fields:
                off, dt_id, _ = fields[inten_name]
                dt = np.dtype(_PC2_DTYPE[dt_id]).newbyteorder(endian)
                pts[:, 3] = raw_u8[:, off : off + dt.itemsize].view(dt).ravel().astype(np.float32)
                break

    finite = np.all(np.isfinite(pts[:, :3]), axis=1)
    if not with_time:
        return {"stamp": stamp, "frame_id": frame_id, "points": pts[finite]}

    if "t" not in fields:
        raise ValueError(
            f"point cloud of frame '{frame_id}' has no per-point time field 't' "
            f"(fields: {sorted(fields)})"
        )
    timed = np.zeros((n_pts, 5), dtype=np.float64)
    timed[:, :4] = pts
    if n_pts > 0 and len(cloud_bytes) >= n_pts * point_step:
        off, dt_id, _ = fields["t"]
        dt = np.dtype(_PC2_DTYPE[dt_id]).newbyteorder(endian)
        timed[:, 4] = (
            np.ascontiguousarray(raw_u8[:, off : off + dt.itemsize]).view(dt).ravel().astype(np.float64)
            * 1e-9
        )
    return {"stamp": stamp, "frame_id": frame_id, "points": timed[finite]}


def decode_ros1_navsatfix(raw: bytes) -> Dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    status, service = buf.read_fmt("<bH")
    lat, lon, alt = buf.read_fmt("<3d")
    cov = list(buf.read_fmt("<9d"))
    cov_type = buf.read_u8()
    return {
        "stamp": stamp,
        "frame_id": frame_id,
        "status": int(status),
        "service": int(service),
        "lat": float(lat),
        "lon": float(lon),
        "alt": float(alt),
        "cov": cov,
        "cov_type": int(cov_type),
    }


def decode_ros1_odom(raw: bytes) -> Dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    child_frame_id = buf.read_str()
    px, py, pz, qx, qy, qz, qw = buf.read_fmt("<7d")
    return {
        "stamp": stamp,
        "frame_id": frame_id,
        "child_frame_id": child_frame_id,
        "pos": (float(px), float(py), float(pz)),
        "quat_xyzw": (float(qx), float(qy), float(qz), float(qw)),
    }


def decode_ros1_tf(raw: bytes) -> List[Dict[str, Any]]:
    buf = _Buf(raw)
    n = buf.read_u32()
    tfs = []
    for _ in range(n):
        _, stamp, parent = buf.read_header()
        child = buf.read_str()
        tx, ty, tz, qx, qy, qz, qw = buf.read_fmt("<7d")
        tfs.append(
            {
                "stamp": stamp,
                "parent": parent.lstrip("/"),
                "child": child.lstrip("/"),
                "T_parent_child": se3_from_quat_t([qx, qy, qz, qw], [tx, ty, tz]),
            }
        )
    return tfs


# ---------------------------------------------------------------------------
# Pure-Python ROS 1 Bag v2.0 record iterator
# ---------------------------------------------------------------------------


def _parse_bag_header_fields(blob: bytes) -> Dict[str, bytes]:
    fields: Dict[str, bytes] = {}
    pos = 0
    n = len(blob)
    while pos + 4 <= n:
        (flen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        entry = blob[pos : pos + flen]
        pos += flen
        eq = entry.find(b"=")
        if eq >= 0:
            fields[entry[:eq].decode("ascii", errors="ignore")] = entry[eq + 1 :]
    return fields


def _iter_bag_records(blob: bytes) -> Iterator[Tuple[Dict[str, bytes], bytes]]:
    pos = 0
    n = len(blob)
    while pos + 4 <= n:
        (hlen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        if pos + hlen + 4 > n:
            break
        header = _parse_bag_header_fields(blob[pos : pos + hlen])
        pos += hlen
        (dlen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        data = blob[pos : pos + dlen]
        pos += dlen
        yield header, data


@dataclass
class BagMessage:
    topic: str
    msgtype: str
    timestamp: float
    raw: bytes


@dataclass
class BagChunkInfo:
    chunk_pos: int
    start_time: float
    end_time: float
    conn_counts: Dict[int, int]


def peek_ros1_header_stamp(raw: bytes) -> float:
    """Read ``std_msgs/Header.stamp`` (seconds) from a serialized ROS 1 message without full decode."""
    _, secs, nsecs = struct.unpack_from("<III", raw, 0)
    return float(secs) + float(nsecs) * 1e-9


def read_ros1_bag_index(
    bag_path: PathLike,
) -> Tuple[Dict[int, Tuple[str, str]], List[BagChunkInfo]]:
    """Read connections and ChunkInfo index directly from a ROS 1 V2.0 bag footer.

    Enables O(1)-seek random access to chunks overlapping target timestamps/topics
    without sequentially scanning multi-gigabyte bags.
    """
    conns: Dict[int, Tuple[str, str]] = {}
    chunks: List[BagChunkInfo] = []
    with open(bag_path, "rb") as f:
        magic = f.readline()
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"{bag_path} is not a ROS 1 V2.0 bag file (got {magic!r})")
        hlen_b = f.read(4)
        if len(hlen_b) < 4:
            return conns, chunks
        (hlen,) = struct.unpack("<I", hlen_b)
        hdr = _parse_bag_header_fields(f.read(hlen))
        (dlen,) = struct.unpack("<I", f.read(4))
        if hdr.get("op", b"\x00")[0] != 0x03 or "index_pos" not in hdr:
            return conns, chunks
        (index_pos,) = struct.unpack("<Q", hdr["index_pos"])
        if index_pos == 0:
            return conns, chunks

        f.seek(index_pos)
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            (hl,) = struct.unpack("<I", b)
            h = _parse_bag_header_fields(f.read(hl))
            (dl,) = struct.unpack("<I", f.read(4))
            data = f.read(dl)
            op = h.get("op", b"\x00")[0]
            if op == 0x07:  # Connection
                (cid,) = struct.unpack("<I", h["conn"])
                topic = h["topic"].decode("utf-8", errors="replace")
                cdata = _parse_bag_header_fields(data)
                msgtype = cdata.get("type", b"").decode("utf-8", errors="replace")
                conns[cid] = (topic, msgtype)
            elif op == 0x06:  # ChunkInfo
                (cpos,) = struct.unpack("<Q", h["chunk_pos"])
                st_s, st_ns = struct.unpack("<II", h["start_time"])
                et_s, et_ns = struct.unpack("<II", h["end_time"])
                (cnt,) = struct.unpack("<I", h["count"])
                conn_counts: Dict[int, int] = {}
                for i in range(cnt):
                    cid_i, c_i = struct.unpack_from("<II", data, i * 8)
                    conn_counts[cid_i] = c_i
                chunks.append(
                    BagChunkInfo(
                        chunk_pos=int(cpos),
                        start_time=float(st_s) + float(st_ns) * 1e-9,
                        end_time=float(et_s) + float(et_ns) * 1e-9,
                        conn_counts=conn_counts,
                    )
                )
    chunks.sort(key=lambda c: c.start_time)
    return conns, chunks


def _merge_time_windows(
    windows: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    if not windows:
        return []
    sw = sorted((float(a), float(b)) for a, b in windows)
    merged: List[Tuple[float, float]] = [sw[0]]
    for a, b in sw[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _select_bag_chunks(
    conns: Dict[int, Tuple[str, str]],
    chunks: Sequence[BagChunkInfo],
    topics: Optional[Sequence[str]],
    time_windows: Optional[Sequence[Tuple[float, float]]],
) -> Tuple[set, List[BagChunkInfo]]:
    """Connection ids of the wanted topics and the chunks that hold them inside the time windows."""
    topic_set = set(topics) if topics is not None else None
    wanted_cids = {
        cid for cid, (t, _) in conns.items() if topic_set is None or t in topic_set
    }
    selected_chunks: List[BagChunkInfo] = []
    if not wanted_cids:
        return wanted_cids, selected_chunks

    merged_wins = _merge_time_windows(time_windows) if time_windows is not None else None
    win_idx = 0
    for ch in chunks:
        if not any(cid in ch.conn_counts for cid in wanted_cids):
            continue
        if merged_wins is not None:
            while win_idx < len(merged_wins) and merged_wins[win_idx][1] < ch.start_time:
                win_idx += 1
            if win_idx >= len(merged_wins):
                break
            if ch.end_time < merged_wins[win_idx][0]:
                continue
        selected_chunks.append(ch)
    return wanted_cids, selected_chunks


def iter_ros1_bag_indexed(
    bag_path: PathLike,
    topics: Optional[Sequence[str]] = None,
    time_windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> Iterator[BagMessage]:
    """Fast chunk-indexed ROS 1 bag iterator skipping irrelevant topics & time windows.

    Falls back cleanly to ``iter_ros1_bag`` if the bag is unindexed.
    """
    conns, chunks = read_ros1_bag_index(bag_path)
    if not chunks or not conns:
        yield from iter_ros1_bag(bag_path, topics=topics)
        return

    wanted_cids, selected_chunks = _select_bag_chunks(conns, chunks, topics, time_windows)
    if not selected_chunks:
        return

    with open(bag_path, "rb") as f:
        for ch in selected_chunks:
            f.seek(ch.chunk_pos)
            hlen_b = f.read(4)
            if len(hlen_b) < 4:
                continue
            (hlen,) = struct.unpack("<I", hlen_b)
            header = _parse_bag_header_fields(f.read(hlen))
            (dlen,) = struct.unpack("<I", f.read(4))
            if header.get("op", b"\x00")[0] != 0x05:
                continue
            comp = header.get("compression", b"none").decode("ascii", errors="ignore")
            chunk_raw = f.read(dlen)
            if comp == "none":
                chunk_bytes = chunk_raw
            elif comp == "bz2":
                chunk_bytes = bz2.decompress(chunk_raw)
            elif comp == "lz4":
                import lz4.frame  # type: ignore

                chunk_bytes = lz4.frame.decompress(chunk_raw)
            else:
                raise RuntimeError(f"Unsupported ROS bag compression: {comp}")

            for sub_hdr, sub_data in _iter_bag_records(chunk_bytes):
                if sub_hdr.get("op", b"\x00")[0] != 0x02:
                    continue
                (cid,) = struct.unpack("<I", sub_hdr["conn"])
                if cid not in wanted_cids:
                    continue
                tname, mtype = conns[cid]
                secs, nsecs = struct.unpack("<II", sub_hdr["time"])
                yield BagMessage(
                    topic=tname,
                    msgtype=mtype,
                    timestamp=float(secs) + float(nsecs) * 1e-9,
                    raw=sub_data,
                )


def iter_ros1_bag_small_topics(
    bag_path: PathLike,
    topics: Sequence[str],
    time_windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> Iterator[BagMessage]:
    """Read the messages of low-volume topics without loading the chunks they sit in.

    A RELLIS-3D bag is tens of gigabytes of images and clouds with the small messages (IMU,
    camera info) spread over nearly all chunks. Each chunk is followed by index records
    (``IndexData``) that give the position of every message in it; this reader seeks to those
    positions. Compressed chunks cannot be seeked into and are decompressed as a whole.
    Messages come in file order per chunk; ``timestamp`` is the time the bag received them.
    """
    conns, chunks = read_ros1_bag_index(bag_path)
    if not chunks or not conns:
        yield from iter_ros1_bag(bag_path, topics=topics)
        return

    wanted_cids, selected_chunks = _select_bag_chunks(conns, chunks, topics, time_windows)
    if not selected_chunks:
        return

    with open(bag_path, "rb") as f:
        for ch in selected_chunks:
            f.seek(ch.chunk_pos)
            hlen_b = f.read(4)
            if len(hlen_b) < 4:
                continue
            (hlen,) = struct.unpack("<I", hlen_b)
            header = _parse_bag_header_fields(f.read(hlen))
            (dlen,) = struct.unpack("<I", f.read(4))
            if header.get("op", b"\x00")[0] != 0x05:
                continue
            comp = header.get("compression", b"none").decode("ascii", errors="ignore")
            data_pos = f.tell()

            if comp != "none":
                chunk_raw = f.read(dlen)
                if comp == "bz2":
                    chunk_bytes = bz2.decompress(chunk_raw)
                elif comp == "lz4":
                    import lz4.frame  # type: ignore

                    chunk_bytes = lz4.frame.decompress(chunk_raw)
                else:
                    raise RuntimeError(f"Unsupported ROS bag compression: {comp}")
                for sub_hdr, sub_data in _iter_bag_records(chunk_bytes):
                    if sub_hdr.get("op", b"\x00")[0] != 0x02:
                        continue
                    (cid,) = struct.unpack("<I", sub_hdr["conn"])
                    if cid not in wanted_cids:
                        continue
                    tname, mtype = conns[cid]
                    secs, nsecs = struct.unpack("<II", sub_hdr["time"])
                    yield BagMessage(
                        topic=tname,
                        msgtype=mtype,
                        timestamp=float(secs) + float(nsecs) * 1e-9,
                        raw=sub_data,
                    )
                continue

            # Uncompressed chunk: skip its content and read the index records behind it
            f.seek(data_pos + dlen)
            offsets: List[Tuple[int, int]] = []
            for _ in range(len(ch.conn_counts)):
                b = f.read(4)
                if len(b) < 4:
                    break
                (hl,) = struct.unpack("<I", b)
                h = _parse_bag_header_fields(f.read(hl))
                (dl,) = struct.unpack("<I", f.read(4))
                idx_data = f.read(dl)
                if h.get("op", b"\x00")[0] != 0x04:
                    break
                (cid,) = struct.unpack("<I", h["conn"])
                if cid not in wanted_cids:
                    continue
                (cnt,) = struct.unpack("<I", h["count"])
                for i in range(cnt):
                    _, _, off = struct.unpack_from("<III", idx_data, i * 12)
                    offsets.append((int(off), cid))
            offsets.sort()

            for off, cid in offsets:
                f.seek(data_pos + off)
                (hl,) = struct.unpack("<I", f.read(4))
                h = _parse_bag_header_fields(f.read(hl))
                (dl,) = struct.unpack("<I", f.read(4))
                if h.get("op", b"\x00")[0] != 0x02:
                    continue
                tname, mtype = conns[cid]
                secs, nsecs = struct.unpack("<II", h["time"])
                yield BagMessage(
                    topic=tname,
                    msgtype=mtype,
                    timestamp=float(secs) + float(nsecs) * 1e-9,
                    raw=f.read(dl),
                )


OS1_IMU_TOPIC = "/os1_cloud_node/imu"
PYLON_CAMERA_INFO_TOPIC = "/pylon_camera_node/camera_info"


def read_gyro_and_camera_stamps(
    bag_path: PathLike,
    time_windows: Optional[Sequence[Tuple[float, float]]] = None,
    gyro_topic: str = OS1_IMU_TOPIC,
    camera_info_topic: str = PYLON_CAMERA_INFO_TOPIC,
) -> Dict[str, np.ndarray]:
    """Read what motion correction needs besides images and clouds.

    Returns ``gyro_times`` (N, header stamps in seconds, increasing), ``gyro`` (N x 3, rad/s in
    the IMU axes) and ``camera_stamps`` (M, sorted header stamps of the Basler camera).
    """
    gyro_t: List[float] = []
    gyro_w: List[Tuple[float, float, float]] = []
    cam_t: List[float] = []
    for msg in iter_ros1_bag_small_topics(
        bag_path, topics=(gyro_topic, camera_info_topic), time_windows=time_windows
    ):
        if msg.topic == gyro_topic:
            imu = decode_ros1_imu(msg.raw)
            gyro_t.append(imu["stamp"])
            gyro_w.append(imu["gyro"])
        else:
            cam_t.append(peek_ros1_header_stamp(msg.raw))

    t = np.asarray(gyro_t, dtype=np.float64)
    w = np.asarray(gyro_w, dtype=np.float64).reshape(-1, 3)
    if t.shape[0] > 1:
        order = np.argsort(t, kind="stable")
        t, w = t[order], w[order]
        keep = np.concatenate([[True], np.diff(t) > 0.0])
        t, w = t[keep], w[keep]
    return {
        "gyro_times": t,
        "gyro": w,
        "camera_stamps": np.sort(np.asarray(cam_t, dtype=np.float64)),
    }


def iter_ros1_bag(
    bag_path: PathLike,
    topics: Optional[Sequence[str]] = None,
) -> Iterator[BagMessage]:
    """Iterate messages from a ROS 1 ``.bag`` file.

    Automatically uses ``rosbags`` if installed (supporting LZ4/BZ2/uncompressed),
    otherwise falls back to the built-in ROS 1 Bag v2.0 parser (uncompressed & BZ2).
    """
    topic_set = set(topics) if topics is not None else None
    try:
        from rosbags.rosbag1 import Reader as RosbagsReader  # type: ignore

        with RosbagsReader(str(bag_path)) as reader:
            conns = [
                c for c in reader.connections if topic_set is None or c.topic in topic_set
            ]
            for conn, ts_ns, raw in reader.messages(connections=conns):
                yield BagMessage(
                    topic=conn.topic,
                    msgtype=conn.msgtype,
                    timestamp=float(ts_ns) * 1e-9,
                    raw=bytes(raw),
                )
        return
    except ImportError:
        pass

    # Built-in pure-Python ROS 1 Bag v2.0 reader
    with open(bag_path, "rb") as f:
        magic = f.readline()
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"{bag_path} is not a ROS 1 V2.0 bag file (got {magic!r})")

        conns: Dict[int, Tuple[str, str]] = {}
        while True:
            hlen_bytes = f.read(4)
            if len(hlen_bytes) < 4:
                break
            (hlen,) = struct.unpack("<I", hlen_bytes)
            header = _parse_bag_header_fields(f.read(hlen))
            (dlen,) = struct.unpack("<I", f.read(4))
            op = header.get("op", b"\x00")[0]

            if op == 0x07:  # Connection
                conn_id = struct.unpack("<I", header["conn"])[0]
                topic = header["topic"].decode("utf-8", errors="replace")
                cdata = _parse_bag_header_fields(f.read(dlen))
                msgtype = cdata.get("type", b"").decode("utf-8", errors="replace")
                conns[conn_id] = (topic, msgtype)
            elif op == 0x05:  # Chunk
                comp = header.get("compression", b"none").decode("ascii", errors="ignore")
                chunk_raw = f.read(dlen)
                if comp == "none":
                    chunk_bytes = chunk_raw
                elif comp == "bz2":
                    chunk_bytes = bz2.decompress(chunk_raw)
                elif comp == "lz4":
                    try:
                        import lz4.frame  # type: ignore

                        chunk_bytes = lz4.frame.decompress(chunk_raw)
                    except ImportError as exc:
                        raise RuntimeError(
                            "Bag uses LZ4 compression; install 'rosbags' or 'lz4' "
                            "(pip install rosbags lz4) to read it."
                        ) from exc
                else:
                    raise RuntimeError(f"Unsupported ROS bag compression: {comp}")

                for sub_hdr, sub_data in _iter_bag_records(chunk_bytes):
                    sub_op = sub_hdr.get("op", b"\x00")[0]
                    if sub_op == 0x07:
                        cid = struct.unpack("<I", sub_hdr["conn"])[0]
                        tname = sub_hdr["topic"].decode("utf-8", errors="replace")
                        cdata = _parse_bag_header_fields(sub_data)
                        mtype = cdata.get("type", b"").decode("utf-8", errors="replace")
                        conns[cid] = (tname, mtype)
                    elif sub_op == 0x02:  # Message data
                        cid = struct.unpack("<I", sub_hdr["conn"])[0]
                        if cid not in conns:
                            continue
                        tname, mtype = conns[cid]
                        if topic_set is not None and tname not in topic_set:
                            continue
                        secs, nsecs = struct.unpack("<II", sub_hdr["time"])
                        yield BagMessage(
                            topic=tname,
                            msgtype=mtype,
                            timestamp=float(secs) + float(nsecs) * 1e-9,
                            raw=sub_data,
                        )
            elif op == 0x02:  # Unchunked message data
                cid = struct.unpack("<I", header["conn"])[0]
                data = f.read(dlen)
                if cid in conns:
                    tname, mtype = conns[cid]
                    if topic_set is None or tname in topic_set:
                        secs, nsecs = struct.unpack("<II", header["time"])
                        yield BagMessage(
                            topic=tname,
                            msgtype=mtype,
                            timestamp=float(secs) + float(nsecs) * 1e-9,
                            raw=data,
                        )
            else:
                f.seek(dlen, 1)


def extract_rellis_bag(
    bag_path: PathLike,
    output_dir: PathLike,
    max_frames: int = 100,
    sync_slop_sec: float = 0.05,
    stride: int = 1,
) -> Dict[str, Any]:
    """Extract synchronized multi-sensor frames, IMU streams, CameraInfo, and TF from a RELLIS-3D bag."""
    out = Path(output_dir)
    for sub in ("os1_bin", "vel_bin", "pylon_img", "nerian_left", "nerian_right", "imu", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    topics_of_interest = [
        "/os1_cloud_node/points",
        "/velodyne_points",
        "/pylon_camera_node/image_raw",
        "/pylon_camera_node/image_rect_color",
        "/pylon_camera_node/camera_info",
        "/nerian/left/image_raw",
        "/nerian/right/image_raw",
        "/nerian_left/image_rect_color",
        "/nerian_right/image_rect_color",
        "/nerian_left/image_color",
        "/nerian_right/image_color",
        "/nerian_stereo/left_image",
        "/nerian_stereo/right_image",
        "/nerian/left/camera_info",
        "/nerian/right/camera_info",
        "/nerian_left/camera_info",
        "/nerian_right/camera_info",
        "/vectornav/IMU",
        "/os1_cloud_node/imu",
        "/imu/data_raw",
        "/tf_static",
    ]

    # Streaming extraction with latest-message cache per modality (low RAM even on multi-GB bags)
    latest: Dict[str, Tuple[float, bytes]] = {}
    cam_infos: Dict[str, Dict[str, Any]] = {}
    tf_static: Dict[str, Dict[str, Any]] = {}
    manifest: List[Dict[str, Any]] = []
    os1_seen = 0
    saved = 0

    imu_writers: Dict[str, Any] = {}
    imu_files: Dict[str, Any] = {}
    imu_topic_map = {
        "/vectornav/IMU": "vectornav_imu.csv",
        "/os1_cloud_node/imu": "os1_imu.csv",
        "/imu/data_raw": "warthog_imu.csv",
    }
    imu_counts = {k: 0 for k in imu_topic_map}

    def _save_synced_frame(t_ref: float, os1_raw: bytes) -> None:
        nonlocal saved
        fid = f"{saved:06d}"
        entry: Dict[str, Any] = {"frame_id": fid, "timestamp": t_ref}

        pts_os1 = decode_ros1_pointcloud2(os1_raw)["points"]
        pts_os1.astype(np.float32).tofile(out / "os1_bin" / f"{fid}.bin")
        entry["os1_bin"] = f"os1_bin/{fid}.bin"

        if "vel" in latest and abs(latest["vel"][0] - t_ref) <= sync_slop_sec:
            pts_vel = decode_ros1_pointcloud2(latest["vel"][1])["points"]
            pts_vel.astype(np.float32).tofile(out / "vel_bin" / f"{fid}.bin")
            entry["vel_bin"] = f"vel_bin/{fid}.bin"

        if "pylon" in latest and abs(latest["pylon"][0] - t_ref) <= sync_slop_sec:
            img = decode_ros1_image(latest["pylon"][1])["image"]
            cv2.imwrite(str(out / "pylon_img" / f"{fid}.png"), img)
            entry["pylon_img"] = f"pylon_img/{fid}.png"

        if "nleft" in latest and abs(latest["nleft"][0] - t_ref) <= sync_slop_sec:
            cv2.imwrite(str(out / "nerian_left" / f"{fid}.png"), decode_ros1_image(latest["nleft"][1])["image"])
            entry["nerian_left"] = f"nerian_left/{fid}.png"

        if "nright" in latest and abs(latest["nright"][0] - t_ref) <= sync_slop_sec:
            cv2.imwrite(str(out / "nerian_right" / f"{fid}.png"), decode_ros1_image(latest["nright"][1])["image"])
            entry["nerian_right"] = f"nerian_right/{fid}.png"

        manifest.append(entry)
        saved += 1

    try:
        for topic, fname in imu_topic_map.items():
            fh = open(out / "imu" / fname, "w", newline="", encoding="utf-8")
            wr = csv.writer(fh)
            wr.writerow(["timestamp", "wx", "wy", "wz", "ax", "ay", "az", "qx", "qy", "qz", "qw"])
            imu_files[topic] = fh
            imu_writers[topic] = wr

        for msg in iter_ros1_bag(bag_path, topics=topics_of_interest):
            if msg.topic in imu_writers:
                d = decode_ros1_imu(msg.raw)
                imu_writers[msg.topic].writerow(
                    [
                        f"{d['stamp']:.9f}",
                        *d["gyro"],
                        *d["accel"],
                        *d["quat_xyzw"],
                    ]
                )
                imu_counts[msg.topic] += 1
            elif msg.topic == "/velodyne_points":
                latest["vel"] = (msg.timestamp, msg.raw)
            elif msg.topic in ("/pylon_camera_node/image_raw", "/pylon_camera_node/image_rect_color"):
                latest["pylon"] = (msg.timestamp, msg.raw)
            elif msg.topic in (
                "/nerian/left/image_raw",
                "/nerian_left/image_rect_color",
                "/nerian_left/image_color",
                "/nerian_stereo/left_image",
            ):
                latest["nleft"] = (msg.timestamp, msg.raw)
            elif msg.topic in (
                "/nerian/right/image_raw",
                "/nerian_right/image_rect_color",
                "/nerian_right/image_color",
                "/nerian_stereo/right_image",
            ):
                latest["nright"] = (msg.timestamp, msg.raw)
            elif msg.topic == "/os1_cloud_node/points":
                if saved < max_frames and (os1_seen % max(1, stride) == 0):
                    _save_synced_frame(msg.timestamp, msg.raw)
                os1_seen += 1
            elif msg.topic.endswith("camera_info") and msg.topic not in cam_infos:
                cam_infos[msg.topic] = decode_ros1_camera_info(msg.raw)
            elif msg.topic == "/tf_static":
                for tf in decode_ros1_tf(msg.raw):
                    key = f"{tf['parent']}->{tf['child']}"
                    tf_static[key] = tf["T_parent_child"].tolist()
    finally:
        for fh in imu_files.values():
            fh.close()

    with open(out / "meta" / "camera_infos.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cam_infos, f, sort_keys=False)
    with open(out / "meta" / "tf_static.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(tf_static, f, sort_keys=False)
    with open(out / "meta" / "manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"frames": manifest, "imu_counts": imu_counts}, f, sort_keys=False)

    return {"frames_extracted": saved, "os1_total_scans": os1_seen, "imu_counts": imu_counts, "camera_info_topics": list(cam_infos.keys())}


_NERIAN_LEFT_TOPICS = (
    "/nerian/left/image_raw",
    "/nerian_left/image_rect_color",
    "/nerian_left/image_color",
    "/nerian_stereo/left_image",
)
_NERIAN_RIGHT_TOPICS = (
    "/nerian/right/image_raw",
    "/nerian_right/image_rect_color",
    "/nerian_right/image_color",
    "/nerian_stereo/right_image",
)
_OS1_TOPICS = ("/os1_cloud_node/points",)


def iter_synced_stereo_frames(
    bag_path: PathLike,
    target_frames: Optional[Sequence[Tuple[str, float]]] = None,
    max_nerian_pair_dt: float = 0.005,
    max_target_slop: float = 0.08,
    max_os1_slop: float = 0.10,
    bag_latency_pad: Tuple[float, float] = (-0.15, 0.45),
    stride: int = 1,
    max_frames: Optional[int] = None,
    include_os1: bool = True,
    os1_point_time: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream hardware-timestamp-synchronized (Nerian L/R, Ouster OS1-64) frames from a ROS bag.

    Synchronizes strictly on ``std_msgs/Header.stamp`` rather than bag write time (avoiding
    ~90 ms ROS transport skew between Basler, Nerian, and Ouster). When ``target_frames``
    ``[(stem, target_header_stamp), ...]`` is provided, uses chunk-indexed bag seeking to
    skip irrelevant chunks and yields one matched stereo+LiDAR bundle per target frame.
    With ``os1_point_time`` the Ouster points are N x 5 float64, the fifth column being the
    time of each point in seconds after ``os1_ts`` (needed for motion correction).
    """
    topics = list(_NERIAN_LEFT_TOPICS) + list(_NERIAN_RIGHT_TOPICS)
    if include_os1:
        topics.extend(_OS1_TOPICS)

    left_set = set(_NERIAN_LEFT_TOPICS)
    right_set = set(_NERIAN_RIGHT_TOPICS)
    os1_set = set(_OS1_TOPICS)

    if target_frames is not None:
        sorted_targets = sorted(
            [(str(stem), float(ts)) for stem, ts in target_frames],
            key=lambda x: x[1],
        )
        if not sorted_targets:
            return
        pad_lo, pad_hi = bag_latency_pad
        windows = [(ts + pad_lo, ts + pad_hi) for _, ts in sorted_targets]

        left_buf: List[Tuple[float, bytes]] = []
        right_buf: List[Tuple[float, bytes]] = []
        os1_buf: List[Tuple[float, bytes]] = []
        t_idx = 0
        yielded = 0

        def _flush_ready(horizon_ts: float, force: bool = False) -> Iterator[Dict[str, Any]]:
            nonlocal t_idx, yielded
            while t_idx < len(sorted_targets):
                stem, t_tgt = sorted_targets[t_idx]
                if not force and horizon_ts < t_tgt + max(max_target_slop, max_os1_slop) + 0.08:
                    break
                t_idx += 1

                # Find best synchronized (L, R) Nerian pair closest to t_tgt
                best_pair: Optional[Tuple[float, float, bytes, bytes]] = None
                best_dt = max_target_slop + 1e-6
                for tl, rl_raw in left_buf:
                    dt_t = abs(tl - t_tgt)
                    if dt_t >= best_dt:
                        continue
                    # Nearest right image matching tl
                    best_r_raw: Optional[bytes] = None
                    best_r_dt = max_nerian_pair_dt + 1e-6
                    for tr, rr_raw in right_buf:
                        dtr = abs(tr - tl)
                        if dtr < best_r_dt:
                            best_r_dt = dtr
                            best_r_raw = rr_raw
                    if best_r_raw is not None:
                        best_dt = dt_t
                        best_pair = (tl, tl - t_tgt, rl_raw, best_r_raw)

                if best_pair is None:
                    continue

                t_ner, dt_ner_tgt, rl_raw, rr_raw = best_pair
                os1_pts: Optional[np.ndarray] = None
                t_os1: Optional[float] = None
                dt_os1_ner: Optional[float] = None
                if include_os1 and os1_buf:
                    best_o = min(os1_buf, key=lambda x: abs(x[0] - t_ner))
                    if abs(best_o[0] - t_ner) <= max_os1_slop:
                        t_os1 = best_o[0]
                        dt_os1_ner = t_os1 - t_ner
                        os1_pts = decode_ros1_pointcloud2(best_o[1], with_time=os1_point_time)[
                            "points"
                        ]

                img_l = decode_ros1_image(rl_raw)["image"]
                img_r = decode_ros1_image(rr_raw)["image"]
                yielded += 1
                yield {
                    "stem": stem,
                    "target_ts": t_tgt,
                    "nerian_ts": t_ner,
                    "os1_ts": t_os1,
                    "dt_nerian_target": dt_ner_tgt,
                    "dt_os1_nerian": dt_os1_ner,
                    "img_left": img_l,
                    "img_right": img_r,
                    "os1_points": os1_pts,
                }
                if max_frames is not None and yielded >= max_frames:
                    t_idx = len(sorted_targets)
                    return

            # Prune buffers older than next unresolved target - 0.5 s
            if t_idx < len(sorted_targets):
                cutoff = sorted_targets[t_idx][1] - 0.5
                left_buf[:] = [x for x in left_buf if x[0] >= cutoff]
                right_buf[:] = [x for x in right_buf if x[0] >= cutoff]
                os1_buf[:] = [x for x in os1_buf if x[0] >= cutoff]

        max_hdr_seen = -1.0
        for msg in iter_ros1_bag_indexed(bag_path, topics=topics, time_windows=windows):
            hst = peek_ros1_header_stamp(msg.raw)
            if msg.topic in left_set:
                left_buf.append((hst, msg.raw))
            elif msg.topic in right_set:
                right_buf.append((hst, msg.raw))
            elif msg.topic in os1_set:
                os1_buf.append((hst, msg.raw))
            if hst > max_hdr_seen:
                max_hdr_seen = hst
                yield from _flush_ready(max_hdr_seen, force=False)
                if t_idx >= len(sorted_targets):
                    return

        yield from _flush_ready(float("inf"), force=True)
        return

    # Unfiltered mode: stream all synchronized Nerian stereo pairs (+ nearest Ouster)
    left_buf = []
    right_buf = []
    os1_buf = []
    pair_idx = 0
    yielded = 0

    def _flush_unfiltered(horizon_ts: float, force: bool = False) -> Iterator[Dict[str, Any]]:
        nonlocal pair_idx, yielded
        keep_left: List[Tuple[float, bytes]] = []
        for tl, rl_raw in left_buf:
            if not force and horizon_ts < tl + max_os1_slop + 0.08:
                keep_left.append((tl, rl_raw))
                continue
            best_r = min(right_buf, key=lambda x: abs(x[0] - tl)) if right_buf else None
            if best_r is None or abs(best_r[0] - tl) > max_nerian_pair_dt:
                continue
            if pair_idx % max(1, stride) == 0:
                os1_pts: Optional[np.ndarray] = None
                t_os1: Optional[float] = None
                dt_os1_ner: Optional[float] = None
                if include_os1 and os1_buf:
                    best_o = min(os1_buf, key=lambda x: abs(x[0] - tl))
                    if abs(best_o[0] - tl) <= max_os1_slop:
                        t_os1 = best_o[0]
                        dt_os1_ner = t_os1 - tl
                        os1_pts = decode_ros1_pointcloud2(best_o[1], with_time=os1_point_time)[
                            "points"
                        ]
                sec_i = int(tl)
                ms_i = int(round((tl - sec_i) * 1000.0))
                if ms_i >= 1000:
                    sec_i += 1
                    ms_i -= 1000
                stem = f"frame{pair_idx:06d}-{sec_i}_{ms_i:03d}"
                yielded += 1
                yield {
                    "stem": stem,
                    "target_ts": tl,
                    "nerian_ts": tl,
                    "os1_ts": t_os1,
                    "dt_nerian_target": 0.0,
                    "dt_os1_nerian": dt_os1_ner,
                    "img_left": decode_ros1_image(rl_raw)["image"],
                    "img_right": decode_ros1_image(best_r[1])["image"],
                    "os1_points": os1_pts,
                }
                if max_frames is not None and yielded >= max_frames:
                    left_buf.clear()
                    return
            pair_idx += 1
        left_buf[:] = keep_left
        if left_buf:
            cutoff = min(x[0] for x in left_buf) - 0.5
        else:
            cutoff = horizon_ts - 0.5
        right_buf[:] = [x for x in right_buf if x[0] >= cutoff]
        os1_buf[:] = [x for x in os1_buf if x[0] >= cutoff]

    max_hdr_seen = -1.0
    for msg in iter_ros1_bag_indexed(bag_path, topics=topics):
        hst = peek_ros1_header_stamp(msg.raw)
        if msg.topic in left_set:
            left_buf.append((hst, msg.raw))
        elif msg.topic in right_set:
            right_buf.append((hst, msg.raw))
        elif msg.topic in os1_set:
            os1_buf.append((hst, msg.raw))
        if hst > max_hdr_seen:
            max_hdr_seen = hst
            yield from _flush_unfiltered(max_hdr_seen, force=False)
            if max_frames is not None and yielded >= max_frames:
                return

    yield from _flush_unfiltered(float("inf"), force=True)
