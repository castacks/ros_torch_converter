"""
Pack a KITTI dataset dir into HDF5 files and back. The layout is the one of the
tartandrive3 mirror on S3: one file per topic, plus _meta.h5 for everything that
is not a topic.

    <run>/_meta.h5                manifest, run-level files, the tf tree
    <run>/<group>/<name>.h5       one topic
    <run>/viz/*.mp4               copied as they are

Every file of the KITTI dir is stored as its bytes, so unpacking gives the same
files back. A frame an optional topic has no message for is a hole, as in the
KITTI dir: nan in timestamps.txt, a nan row in data.txt, and for numbered files
present[frame] is False.

Reading a frame needs no unpack. A packed run is staged: its small files are
put in memory as a KITTI dir once, and the numbered files of one frame per
topic at a time. from_h5 of the datatypes and H5Loader read that dir with the
KITTI readers.
"""
import json
import multiprocessing.util
import os
import re
import shutil
import socket
import tempfile

import h5py
import numpy as np

FORMAT_VERSION = '1.0'
META_FILE = '_meta.h5'
COPIED_DIRS = ('viz',)                           # kept as plain files beside the .h5
SKIPPED_DIRS = ('reannotated_bags',)             # bags are published on their own
# TODO get the numbered files from the converter datatypes, not from names
FRAME_FILE_RE = re.compile(r'^(\d{8})(?!\d)(.*)$')  # 00000012.png -> (12, '.png')

STAGE_PREFIX = f'h5_stage_{socket.gethostname()}_'  # then pid, hostname bc containers can share /dev/shm
MAX_STAGED_RUNS = 4  # runs a process keeps staged, the one used longest ago goes first

# staged runs by (pid, h5_dir), last used at the end. pid bc an open .h5 file
# cannot be shared with a forked worker
_staged = {}


def h5_name(name: str) -> str:
    """Get the dataset name of a file e.g. 'data.txt' -> 'data_txt'"""
    return re.sub(r'[^0-9a-zA-Z]+', '_', name).strip('_')


def write_file(fp: str, data: bytes):
    """Write the bytes of one file, making its dir"""
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, 'wb') as out:
        out.write(data)


def write_bytes(group: h5py.Group, name: str, data: bytes):
    """
    Store the bytes of one file as a uint8 dataset

    Args:
        group (h5py.Group): where to put it
        name (str): dataset name
        data (bytes): file content
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size:
        group.create_dataset(name, data=arr, chunks=(arr.size,), compression='gzip', compression_opts=4)
    else:
        group.create_dataset(name, data=arr)  # an empty dataset cannot be chunked


def pack_modality(mod_dir: str, h5_fp: str, group: str, name: str, n_frames: int) -> dict:
    """
    Pack one topic dir into one HDF5 file

    Args:
        mod_dir (str): topic dir e.g. <run>/sensors/velodyne_1
        h5_fp (str): file to write e.g. <h5 run>/sensors/velodyne_1.h5
        group (str): topic group e.g. 'sensors'
        name (str): topic name e.g. 'velodyne_1'
        n_frames (int): frames the dataset keeps
    Returns:
        entry (dict): manifest entry of the topic, with its kind (per_frame,
            table or raw), suffixes, file count and bytes
    """
    names = sorted(os.listdir(mod_dir))
    frames = {}  # suffix -> {frame idx: file name}
    for fname in names:
        match = FRAME_FILE_RE.match(fname)
        if match:
            frames.setdefault(match.group(2), {})[int(match.group(1))] = fname
    side = [n for n in names if not FRAME_FILE_RE.match(n)]
    odd = [n for n in side if n[0].isdigit()]
    assert not odd, f"{mod_dir} has numbered files that are not 8 digit frames e.g. {odd[0]}"
    kind = 'per_frame' if frames else 'table' if 'data.txt' in side else 'raw'

    os.makedirs(os.path.dirname(h5_fp), exist_ok=True)
    src_bytes = 0
    with h5py.File(h5_fp, 'w') as f:
        f.attrs.update({'format_version': FORMAT_VERSION, 'group': group, 'name': name, 'kind': kind, 'n_frames': n_frames})

        files = f.create_group('files')
        files.attrs['names'] = json.dumps(side)
        for fname in side:
            data = open(os.path.join(mod_dir, fname), 'rb').read()
            write_bytes(files, h5_name(fname), data)
            src_bytes += len(data)

        for suffix, by_idx in sorted(frames.items()):
            assert max(by_idx) < n_frames, f"{mod_dir} has frame {max(by_idx)} but the dataset keeps {n_frames}"
            sizes = np.zeros(n_frames, dtype=np.int64)
            for idx, fname in by_idx.items():
                sizes[idx] = os.path.getsize(os.path.join(mod_dir, fname))
            offsets = np.concatenate([[0], np.cumsum(sizes)])
            present = np.zeros(n_frames, dtype=bool)
            present[list(by_idx)] = True

            g = f.create_group('frames/' + h5_name(suffix))
            g.attrs.update({'suffix': suffix, 'n_frames': n_frames, 'n_present': int(present.sum())})
            blob = g.create_dataset('blob', shape=(int(offsets[-1]),), dtype=np.uint8)
            for idx, fname in sorted(by_idx.items()):
                data = np.fromfile(os.path.join(mod_dir, fname), dtype=np.uint8)
                blob[offsets[idx]:offsets[idx + 1]] = data
            g.create_dataset('offsets', data=offsets, compression='gzip', compression_opts=4)
            g.create_dataset('present', data=present, compression='gzip', compression_opts=4)
            src_bytes += int(offsets[-1])

    return {'group': group, 'name': name, 'kind': kind, 'n_frames': n_frames,
            'h5_relpath': f'{group}/{name}.h5', 'suffixes': [h5_name(s) for s in sorted(frames)],
            'src_file_count': len(names), 'src_bytes': src_bytes}


def pack_run(run_dir: str, h5_dir: str) -> list:
    """
    Pack a KITTI dataset dir into HDF5 files

    Args:
        run_dir (str): KITTI dataset dir
        h5_dir (str): dir to write, must not hold a packed run yet
    Returns:
        manifest (List[dict]): one pack_modality entry per topic
    """
    assert not os.path.exists(os.path.join(h5_dir, META_FILE)), f"{h5_dir} already holds a packed run"
    assert os.path.exists(os.path.join(run_dir, 'target_timestamps.txt')), f"{run_dir} has no target_timestamps.txt"
    n_frames = len(np.loadtxt(os.path.join(run_dir, 'target_timestamps.txt'), ndmin=1))

    manifest = []
    groups = sorted(set(os.listdir(run_dir)) - set(('tf',) + COPIED_DIRS + SKIPPED_DIRS))
    for group in groups:
        if not os.path.isdir(os.path.join(run_dir, group)):
            continue
        for name in sorted(os.listdir(os.path.join(run_dir, group))):
            mod_dir = os.path.join(run_dir, group, name)
            if os.path.isdir(mod_dir):
                manifest.append(pack_modality(mod_dir, os.path.join(h5_dir, group, name + '.h5'), group, name, n_frames))

    os.makedirs(h5_dir, exist_ok=True)
    with h5py.File(os.path.join(h5_dir, META_FILE), 'w') as f:
        f.attrs['format_version'] = FORMAT_VERSION
        f.create_dataset('manifest', data=json.dumps(manifest, indent=1))

        root_names = sorted(n for n in os.listdir(run_dir) if os.path.isfile(os.path.join(run_dir, n)))
        root = f.create_group('root')
        root.attrs['names'] = json.dumps(root_names)
        for fname in root_names:
            write_bytes(root, h5_name(fname), open(os.path.join(run_dir, fname), 'rb').read())

        tf_dir = os.path.join(run_dir, 'tf')
        tf_relpaths = sorted(os.path.relpath(os.path.join(dp, n), tf_dir) for dp, _, fnames in os.walk(tf_dir) for n in fnames)
        tf = f.create_group('tf')
        tf.attrs['relpaths'] = json.dumps(tf_relpaths)
        for relpath in tf_relpaths:
            edge = os.path.dirname(relpath)  # '' for tf/metadata.yaml
            write_bytes(tf.require_group(edge) if edge else tf, os.path.basename(relpath), open(os.path.join(tf_dir, relpath), 'rb').read())

    for name in COPIED_DIRS:
        if os.path.isdir(os.path.join(run_dir, name)):
            shutil.copytree(os.path.join(run_dir, name), os.path.join(h5_dir, name))
    return manifest


def pack_topics(run_dir: str, h5_dir: str, topics: list):
    """
    Add topic dirs to a packed run e.g. outputs computed from it

    Args:
        run_dir (str): dir holding the topics as KITTI topic dirs
        h5_dir (str): dir written by pack_run
        topics (List[str]): as group/name e.g. 'traversability/nav_map',
            none of them in the packed run yet
    """
    with h5py.File(os.path.join(h5_dir, META_FILE), 'r+') as f:
        manifest = json.loads(f['manifest'][()])
        packed = [f"{entry['group']}/{entry['name']}" for entry in manifest]
        for topic in topics:
            assert topic not in packed, f"{h5_dir} already has {topic}"
            group, name = topic.split('/')
            manifest.append(pack_modality(os.path.join(run_dir, topic), os.path.join(h5_dir, topic + '.h5'), group, name, manifest[0]['n_frames']))
        del f['manifest']
        f.create_dataset('manifest', data=json.dumps(manifest, indent=1))


def unpack_run(h5_dir: str, run_dir: str):
    """
    Write a packed run back out as a KITTI dataset dir

    Args:
        h5_dir (str): dir written by pack_run
        run_dir (str): KITTI dataset dir to write, must not exist yet
    """
    assert not os.path.exists(run_dir), f"{run_dir} exists"
    os.makedirs(run_dir)

    with h5py.File(os.path.join(h5_dir, META_FILE), 'r') as f:
        manifest = json.loads(f['manifest'][()])
        for fname in json.loads(f['root'].attrs['names']):
            write_file(os.path.join(run_dir, fname), f['root'][h5_name(fname)][()].tobytes())
        for relpath in json.loads(f['tf'].attrs['relpaths']):
            write_file(os.path.join(run_dir, 'tf', relpath), f['tf'][relpath][()].tobytes())

    for entry in manifest:
        mod_dir = os.path.join(run_dir, entry['group'], entry['name'])
        os.makedirs(mod_dir)
        with h5py.File(os.path.join(h5_dir, entry['h5_relpath']), 'r') as f:
            for fname in json.loads(f['files'].attrs['names']):
                write_file(os.path.join(mod_dir, fname), f['files'][h5_name(fname)][()].tobytes())
            for g in f.get('frames', {}).values():
                offsets, present = g['offsets'][:], g['present'][:]
                for idx in np.flatnonzero(present):
                    write_file(os.path.join(mod_dir, f"{idx:08d}{g.attrs['suffix']}"), g['blob'][offsets[idx]:offsets[idx + 1]].tobytes())

    for name in COPIED_DIRS:
        if os.path.isdir(os.path.join(h5_dir, name)):
            shutil.copytree(os.path.join(h5_dir, name), os.path.join(run_dir, name))


def read_file(topic: h5py.File, name: str) -> bytes:
    """
    Get one side file of a packed topic

    Args:
        topic (h5py.File): open <group>/<name>.h5
        name (str): file name as in the KITTI dir e.g. 'timestamps.txt'
    Returns:
        data (bytes): file content
    """
    return topic['files'][h5_name(name)][()].tobytes()


def read_table(topic: h5py.File, name: str = 'data.txt') -> np.ndarray:
    """
    Get a text table of a packed topic as an array

    Args:
        topic (h5py.File): open <group>/<name>.h5
        name (str): table name e.g. 'data.txt', 'timestamps.txt'
    Returns:
        table (float64): one row per frame, nan rows at holes [F x D]
    """
    rows = read_file(topic, name).decode().splitlines()
    return np.array([row.split() for row in rows], dtype=np.float64)


def read_frame(topic: h5py.File, idx: int, suffix: str = None):
    """
    Get the bytes of one numbered frame file of a packed topic

    Args:
        topic (h5py.File): open <group>/<name>.h5 of a per_frame topic
        idx (int): frame to read
        suffix (str): which numbered file e.g. '.png', '_data.npz'. Can be left
            out when the topic has one kind
    Returns:
        data (bytes): file content e.g. a png to cv2.imdecode, a npy to
            np.load from io.BytesIO. None at a hole
    """
    frames = topic['frames']
    g = frames[h5_name(suffix)] if suffix else frames[next(iter(frames))]
    if not g['present'][idx]:
        return None
    return g['blob'][g['offsets'][idx]:g['offsets'][idx + 1]].tobytes()


def stage_topic(h5_dir: str, topic: str, stage_root: str = '/dev/shm') -> str:
    """
    Put the side files of a packed topic in memory as a KITTI topic dir

    Args:
        h5_dir (str): dir written by pack_run
        topic (str): as group/name e.g. 'sensors/velodyne_1'
        stage_root (str): where staged runs go. Keep it on tmpfs so staging
            does not write to disk
    Returns:
        base_dir (str): KITTI topic dir with e.g. data.txt, timestamps.txt,
            interp_data.txt and no numbered file
    """
    key = (os.getpid(), h5_dir)
    if key not in _staged:
        if not any(k[0] == os.getpid() for k in _staged):
            # a dataloader worker exits without the cleanup of TemporaryDirectory
            multiprocessing.util.Finalize(None, clear_staged, exitpriority=0)
            remove_dead_staged(stage_root)
        _staged[key] = {'tmp': tempfile.TemporaryDirectory(dir=stage_root, prefix=f'{STAGE_PREFIX}{os.getpid()}_'), 'topics': {}}
        own = [k for k in _staged if k[0] == os.getpid()]
        for old in own[:-MAX_STAGED_RUNS]:
            clear_staged(old[1])
    run = _staged[key] = _staged.pop(key)  # last used goes to the end

    base_dir = os.path.join(run['tmp'].name, topic)
    if topic not in run['topics']:
        f = h5py.File(os.path.join(h5_dir, topic + '.h5'), 'r')
        os.makedirs(base_dir)
        for name in json.loads(f['files'].attrs['names']):
            write_file(os.path.join(base_dir, name), read_file(f, name))
        frames = {g.attrs['suffix']: (g['blob'], g['offsets'][:], g['present'][:]) for g in f.get('frames', {}).values()}
        # open file, frame index by suffix, numbered files of the staged frame
        run['topics'][topic] = (f, frames, [])
    return base_dir


def stage_frame(h5_dir: str, topic: str, idx: int, stage_root: str = '/dev/shm') -> str:
    """
    Put one frame of a packed topic in memory as a KITTI topic dir

    The dir holds the side files of the topic and the numbered files of frame
    idx only. Staging the next frame of the same topic replaces them, so read a
    frame before staging another.

    Args:
        h5_dir (str): dir written by pack_run
        topic (str): as group/name e.g. 'sensors/velodyne_1'
        idx (int): frame to stage
        stage_root (str): see stage_topic
    Returns:
        base_dir (str): KITTI topic dir to give to from_kitti
    """
    base_dir = stage_topic(h5_dir, topic, stage_root)
    _, frames, old_fps = _staged[(os.getpid(), h5_dir)]['topics'][topic]

    for fp in old_fps:
        os.remove(fp)
    old_fps.clear()
    for suffix, (blob, offsets, present) in frames.items():
        if present[idx]:
            fp = os.path.join(base_dir, f'{idx:08d}{suffix}')
            write_file(fp, blob[offsets[idx]:offsets[idx + 1]].tobytes())
            old_fps.append(fp)
    return base_dir


def stage_run(h5_dir: str, topics: list, stage_root: str = '/dev/shm') -> str:
    """
    Put the run-level files, the tf tree and the side files of some topics of
    a packed run in memory as a KITTI dataset dir

    Args:
        h5_dir (str): dir written by pack_run
        topics (List[str]): as group/name
        stage_root (str): see stage_topic
    Returns:
        run_dir (str): KITTI dataset dir. Frames come with stage_frame
    """
    for topic in topics:
        stage_topic(h5_dir, topic, stage_root)
    run_dir = _staged[(os.getpid(), h5_dir)]['tmp'].name
    if not os.path.exists(os.path.join(run_dir, 'tf')):
        with h5py.File(os.path.join(h5_dir, META_FILE), 'r') as f:
            for fname in json.loads(f['root'].attrs['names']):
                write_file(os.path.join(run_dir, fname), f['root'][h5_name(fname)][()].tobytes())
            for relpath in json.loads(f['tf'].attrs['relpaths']):
                write_file(os.path.join(run_dir, 'tf', relpath), f['tf'][relpath][()].tobytes())
    return run_dir


def remove_dead_staged(stage_root: str = '/dev/shm'):
    """
    Remove the staged dirs of processes that are gone e.g. a killed dataloader
    worker. Runs when a process stages its first run.

    Args:
        stage_root (str): see stage_topic
    """
    for name in os.listdir(stage_root):
        match = re.match(rf'^{re.escape(STAGE_PREFIX)}(\d+)_', name)
        if match and not os.path.exists(f'/proc/{match.group(1)}'):
            shutil.rmtree(os.path.join(stage_root, name), ignore_errors=True)


def clear_staged(h5_dir: str = None):
    """
    Close the packed runs this process has staged and remove their staged dirs

    Args:
        h5_dir (str): run to clear. All by default
    """
    keys = [k for k in _staged if k[0] == os.getpid() and h5_dir in (None, k[1])]
    for key in keys:
        run = _staged.pop(key)
        for f, _, _ in run['topics'].values():
            f.close()
        run['tmp'].cleanup()
