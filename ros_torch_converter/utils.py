import os
import fcntl
import yaml
import numpy as np
from numpy.typing import ArrayLike
import torch

import warnings
from contextlib import contextmanager

from tartandriver_utils.os_utils import load_yaml, save_yaml

# numpy type of each sensor_msgs/PointField datatype
POINTFIELD_DTYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}

def get_torch_dtype(dtype) -> torch.dtype:
    """
    Get a torch dtype from its name, so a topic config can ask for one

    Args:
        dtype (str | torch.dtype): e.g. 'float64', torch.float32
    Returns:
        dtype (torch.dtype): e.g. torch.float64
    """
    return getattr(torch, dtype) if isinstance(dtype, str) else dtype

# pending text writes while buffered_text_files is open, None = write on every call
#  rows: {file: {'fmt': str, 'fill': float, 'rows': {frame: row}}}
#  info: {topic dir: {key: value}}
_text_buffer = None


@contextmanager
def buffered_text_files():
    """
    Hold row, timestamp and info writes in memory and write each file once

    Writing a frame otherwise re-reads and re-writes the whole text file, so a
    long run spends most of its time on files it already wrote. The files on
    disk end up the same.
    """
    global _text_buffer
    assert _text_buffer is None, "buffered_text_files is already open"
    _text_buffer = {'rows': {}, 'info': {}}
    try:
        yield
    finally:
        pending, _text_buffer = _text_buffer, None
        for fp, entry in pending['rows'].items():
            write_rows(fp, entry['rows'], entry['fmt'], entry['fill'])
        for base_dir, info in pending['info'].items():
            for key, value in info.items():
                update_info_file(base_dir, key, value)


def update_info_file(base_dir, key, value):
    if _text_buffer is not None:
        _text_buffer['info'].setdefault(base_dir, {})[key] = value
        return

    info_fp = os.path.join(base_dir, 'info.yaml')

    if os.path.exists(info_fp):
        info_dict = load_yaml(info_fp) or {}  # guard against empty file during concurrent write

        if key in info_dict and info_dict[key] == value:
            return  # already correct — no write needed (handles parallel workers reading pre-written files)

        if key in info_dict and info_dict[key] != value:
            warnings.simplefilter('once')
            warnings.warn(f'for {base_dir}:{key}, {value} doesnt match previous value {info_dict[key]}! Check that this is correct!')

        info_dict[key] = value

    else:
        info_dict = {key: value}

    save_yaml(info_dict, info_fp)

def read_info_file(base_dir, key, allow_missing=True, default_value="NULL"):
    info_fp = os.path.join(base_dir, 'info.yaml')

    if os.path.exists(info_fp):
        info_dict = load_yaml(info_fp)

        if allow_missing:
            return info_dict.get(key, default_value)
        else:
            return info_dict[key]
    else:
        if allow_missing:
            return default_value
        else:
            raise Exception("Couldnt find frame file and allow_missing=False")

def update_timestamp_file(base_dir: str, idx: int, stamp: float, file='timestamps.txt'):
    """
    Write the stamp of one frame of a topic, growing the stamp file to it

    Frames not written yet are nan, the same as a hole, so valid_frame_mask
    masks them.

    Args:
        base_dir (str): topic dir e.g. <run>/sensors/thermal_left
        idx (int): frame to write
        stamp (float): its stamp
        file (str): stamp file in base_dir
    """
    update_row_file(base_dir, idx, np.array([stamp]), file=file)

def read_timestamp_file(base_dir: str, idx: int | ArrayLike, allow_missing=True, file='timestamps.txt'):
    """
    Read the stamp of one frame or of several frames of a topic

    Args:
        base_dir (str): topic dir e.g. <run>/sensors/thermal_left
        idx (int | ArrayLike): one frame e.g. 5, or several frames as a
            list, ndarray or Tensor of ints e.g. [5, 6, 7]
        allow_missing (bool): give -1 when the topic has no stamp file
        file (str): stamp file in base_dir
    Returns:
        stamp (float | ndarray): float for an int idx, else [len(idx)].
            nan where the topic has no message
    """
    timestamp_fp = os.path.join(base_dir, file)
    if not os.path.exists(timestamp_fp):
        if allow_missing:
            return -1.
        else:
            raise Exception("Couldnt find timestamp file and allow_missing=False")

    else:
        timestamps = np.loadtxt(timestamp_fp).reshape(-1)

        return timestamps[idx]

def read_pointcloud2_fields(msg, names: list) -> np.ndarray:
    """
    Get named per-point fields of a PointCloud2 message as float32 columns

    Args:
        msg (PointCloud2): message to read
        names (List[str]): fields to get e.g. ['intensity', 'ring', 'time']
    Returns:
        columns (float32): one column per name, in the order asked [N x K]
    """
    fields = {f.name: f for f in msg.fields}
    missing = [n for n in names if n not in fields]
    assert not missing, f"PointCloud2 has no fields {missing}, it has {list(fields)}"
    assert not msg.is_bigendian, "big endian PointCloud2 is not supported"

    dtype = np.dtype({
        'names': names,
        'formats': [POINTFIELD_DTYPES[fields[n].datatype] for n in names],
        'offsets': [fields[n].offset for n in names],
        'itemsize': msg.point_step,
    })
    points = np.frombuffer(msg.data, dtype=dtype)
    return np.stack([points[n].astype(np.float32) for n in names], axis=-1)


def update_row_file(base_dir: str, idx: int, row: np.ndarray, file='data.txt', fmt='%.18e', fill=np.nan):
    """
    Write one frame's row into a per-frame text file

    Frames not written yet are fill rows. Inside buffered_text_files the row
    is held and the file is written when that closes.

    Args:
        base_dir (str): topic dir e.g. <run>/sensors/novatel_gps_odom
        idx (int): frame to write
        row (ndarray): values of that frame [D]
        file (str): file in base_dir with one row per frame
        fmt (str): number format, see np.savetxt
        fill (float): value of a frame not written yet
    """
    fp = os.path.join(base_dir, file)
    idx, row = int(idx), np.asarray(row, dtype=np.float64).reshape(-1) # row data alwyas published flat
    if _text_buffer is None:
        write_rows(fp, {idx: row}, fmt, fill)
        return
    entry = _text_buffer['rows'].setdefault(fp, {'fmt': fmt, 'fill': fill, 'rows': {}})
    entry['rows'][idx] = row


def write_rows(fp: str, rows: dict, fmt='%.18e', fill=np.nan):
    """
    Write frames' rows into a per-frame text file, keeping the rows it has

    Args:
        fp (str): file with one row per frame e.g. <topic dir>/data.txt
        rows (dict[int, ndarray]): row per frame to write [D]
        fmt (str): number format, see np.savetxt
        fill (float): value of a frame not written yet
    """
    idxs = np.array(sorted(rows))
    new = np.stack([rows[i] for i in idxs])
    # locked bc the shards of one topic write the same file
    with open(fp, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # an empty file is a new one
            data = np.loadtxt(f).reshape(-1, new.shape[1])
        if data.shape[0] > idxs[-1] and np.array_equal(data[idxs], new, equal_nan=True):
            return
        if data.shape[0] < idxs[-1] + 1:
            pad = np.full((idxs[-1] + 1 - data.shape[0], new.shape[1]), fill)
            data = np.concatenate([data, pad], axis=0)
        data[idxs] = new
        f.seek(0)
        f.truncate()
        np.savetxt(f, data, fmt=fmt)


def pad_remaining_rows(fp: str, n_rows: int):
    """
    Pad a per-frame text file with nan rows up to the dataset frame count

    Args:
        fp (str): file with one row per frame e.g. <topic dir>/data.txt
        n_rows (int): rows the file should have
    """
    if not os.path.exists(fp):
        return
    data = np.loadtxt(fp)
    data = data.reshape(-1) if data.ndim < 2 else data
    if data.shape[0] < n_rows:
        pad = np.full((n_rows - data.shape[0],) + data.shape[1:], np.nan)
        np.savetxt(fp, np.concatenate([data, pad], axis=0))


def valid_frame_mask(run_dir: str, topics: list) -> np.ndarray:
    """
    Get which frames of a KITTI run have every given topic

    A frame without a message for a topic (a hole) has nan in that topic's
    timestamps.txt.

    Args:
        run_dir (str): KITTI run dir
        topics (List[str]): topics as group/name e.g. 'sensors/thermal_left'
    Returns:
        valid (bool): [n_frames]
    """
    n_frames = np.loadtxt(os.path.join(run_dir, 'target_timestamps.txt')).reshape(-1).shape[0]
    valid = np.ones(n_frames, dtype=bool)
    for topic in topics:
        timestamp_fp = os.path.join(run_dir, topic, 'timestamps.txt')
        if not os.path.exists(timestamp_fp):
            return np.zeros(n_frames, dtype=bool)
        valid = valid & np.isfinite(np.loadtxt(timestamp_fp).reshape(-1))
    return valid


def read_frame_stamp(base_dir: str, idx: int | ArrayLike):
    """
    Read the stamp of the frame a from_kitti is about to load

    Every from_kitti reads its stamp here before its data, so each datatype
    fails the same way at a hole. Readers skip holes with valid_frame_mask, which
    masks by the same nan stamp.

    Args:
        base_dir (str): topic dir e.g. <run>/sensors/thermal_left
        idx (int | ArrayLike): one frame e.g. 5 as from_kitti gets, or
            several frames as a list, ndarray or Tensor of ints e.g.
            [5, 6, 7] as from_kitti_multi gets. Raises if any is a hole
    Returns:
        stamp (float | ndarray): float for an int idx, else [len(idx)]
    """
    stamp = read_timestamp_file(base_dir, idx)
    assert np.all(np.isfinite(stamp)), f"{base_dir} has no message at frame {idx}, mask holes with valid_frame_mask"
    return stamp
