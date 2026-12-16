import os
import yaml
import numpy as np
import torch

import warnings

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

def update_info_file(base_dir, key, value):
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

def update_timestamp_file(base_dir, idx, stamp, file='timestamps.txt'):
    timestamp_fp = os.path.join(base_dir, file)

    if os.path.exists(timestamp_fp):
        data = np.loadtxt(timestamp_fp)
        if data.size == 0:  # guard against empty file during concurrent write
            timestamps = -np.ones(idx + 1)
        else:
            timestamps = data.reshape(-1)
            if idx < timestamps.shape[0] and timestamps[idx] == stamp:
                return  # already correct — no write needed (handles parallel workers reading pre-written files)
            if idx >= timestamps.shape[0]:
                temp_timestamps = -np.ones(idx + 1)
                temp_timestamps[:timestamps.shape[0]] = timestamps
                timestamps = temp_timestamps
    else:
        timestamps = -np.ones(idx + 1)

    timestamps[idx] = stamp
    with open(timestamp_fp, 'w') as f:
        np.savetxt(f, timestamps)

def read_timestamp_file(base_dir, idx, allow_missing=True, file='timestamps.txt'):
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


def update_row_file(fp: str, idx: int, row: np.ndarray):
    """
    Write one frame's row into a per-frame text file

    Frames not written yet are nan rows.

    Args:
        fp (str): file with one row per frame e.g. <topic dir>/data.txt
        idx (int): frame to write
        row (ndarray): values of that frame [D]
    """
    n_cols = row.shape[0]
    if os.path.exists(fp):
        data = np.loadtxt(fp).reshape(-1, n_cols)  # reshape for 1-row data
    else:
        data = np.full((idx + 1, n_cols), np.nan)

    if data.shape[0] < idx + 1:
        pad = np.full((idx + 1 - data.shape[0], n_cols), np.nan)
        data = np.concatenate([data, pad], axis=0)

    data[idx] = row
    np.savetxt(fp, data)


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


def valid_frames(run_dir: str, topics: list) -> np.ndarray:
    """
    Get which frames of a KITTI run have every given topic

    A frame without a message for a topic has nan in that topic's
    timestamps.txt. A topic the run does not have is valid nowhere.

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
