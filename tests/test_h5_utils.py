"""
HDF5 packing of a KITTI dir: every file comes back byte for byte, and holes of
an optional topic stay holes.
"""
import filecmp
import io
import multiprocessing
import os
import signal
import shutil

import h5py
import numpy as np
import pytest

from ros_torch_converter.datatypes.pointcloud import PointCloudTorch
from ros_torch_converter import h5_utils
from ros_torch_converter.h5_utils import (clear_staged, pack_modality, pack_run, pack_topics, read_frame, read_table, stage_frame, stage_run,
                                          unpack_run)

N = 8
STAMPS = 100. + 0.1 * np.arange(N)
HOLES = [0, 3, 7]


def make_run(root):
    """
    Write a KITTI dir with a required lidar, an optional camera and an optional
    command with holes, a tf tree, a run-level report and a video

    Args:
        root (str): dir to fill
    """
    np.savetxt(os.path.join(root, 'target_timestamps.txt'), STAMPS)
    open(os.path.join(root, 'dataset_report.md'), 'w').write('| topic |\n')
    holey = STAMPS.copy()
    holey[HOLES] = np.nan
    for name, stamps in (('lidar', STAMPS), ('thermal', holey), ('auto_command', holey)):
        fp = os.path.join(root, 'sensors', name)
        os.makedirs(fp)
        np.savetxt(os.path.join(fp, 'timestamps.txt'), stamps)
        np.savetxt(os.path.join(fp, 'errors.txt'), np.zeros(N))
        open(os.path.join(fp, 'info.yaml'), 'w').write('frame_id: vehicle\n')
    for i in range(N):
        np.save(os.path.join(root, 'sensors', 'lidar', '{:08d}.npy'.format(i)), np.full((i, 4), i, dtype=np.float32))
        if i not in HOLES:
            open(os.path.join(root, 'sensors', 'thermal', '{:08d}.png'.format(i)), 'wb').write(bytes([i]) * (10 + i))
    cmd = np.arange(2. * N).reshape(N, 2)
    cmd[HOLES] = np.nan
    np.savetxt(os.path.join(root, 'sensors', 'auto_command', 'data.txt'), cmd)
    os.makedirs(os.path.join(root, 'tf', 'lidar_to_vehicle'))
    open(os.path.join(root, 'tf', 'metadata.yaml'), 'w').write('transforms: []\n')
    np.savetxt(os.path.join(root, 'tf', 'lidar_to_vehicle', 'static_transform.txt'), np.eye(4)[:3].reshape(1, -1))
    os.makedirs(os.path.join(root, 'viz'))
    open(os.path.join(root, 'viz', 'sensors_thermal.mp4'), 'wb').write(b'video')


def same_tree(a, b):
    """Check two dirs hold the same files with the same bytes, at any depth"""
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(os.path.join(a, d), os.path.join(b, d)) for d in cmp.common_dirs)


def test_roundtrip_is_byte_identical(tmp_path):
    run, packed, back = (str(tmp_path / name) for name in ('run', 'packed', 'back'))
    os.makedirs(run)
    make_run(run)
    manifest = pack_run(run, packed)
    assert {(e['name'], e['kind']) for e in manifest} == {('lidar', 'per_frame'), ('thermal', 'per_frame'), ('auto_command', 'table')}
    assert sorted(os.listdir(packed)) == ['_meta.h5', 'sensors', 'viz']
    assert sorted(os.listdir(os.path.join(packed, 'sensors'))) == ['auto_command.h5', 'lidar.h5', 'thermal.h5']
    unpack_run(packed, back)
    assert same_tree(run, back)


def test_holes_stay_holes(tmp_path):
    run, packed = str(tmp_path / 'run'), str(tmp_path / 'packed')
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    with h5py.File(os.path.join(packed, 'sensors', 'thermal.h5'), 'r') as topic:
        present = topic['frames/png/present'][:]
        assert np.flatnonzero(~present).tolist() == HOLES
        assert np.flatnonzero(np.isnan(read_table(topic, 'timestamps.txt')[:, 0])).tolist() == HOLES
        assert [read_frame(topic, i) is None for i in range(N)] == [i in HOLES for i in range(N)]
        assert read_frame(topic, 4) == bytes([4]) * 14

    with h5py.File(os.path.join(packed, 'sensors', 'auto_command.h5'), 'r') as topic:
        cmd = read_table(topic)
        assert cmd.shape == (N, 2)
        assert np.flatnonzero(np.isnan(cmd).all(axis=1)).tolist() == HOLES
        assert cmd[4].tolist() == [8., 9.]

    with h5py.File(os.path.join(packed, 'sensors', 'lidar.h5'), 'r') as topic:
        assert topic['frames/npy/present'][:].all()
        cloud = np.load(io.BytesIO(read_frame(topic, 5)))
        assert cloud.shape == (5, 4) and (cloud == 5).all()
        assert np.load(io.BytesIO(read_frame(topic, 0))).shape == (0, 4)


def test_pack_rejects_odd_numbered_files(tmp_path):
    mod_dir = tmp_path / 'sensors' / 'lidar'
    mod_dir.mkdir(parents=True)
    (mod_dir / '000012.npy').write_bytes(b'abc')
    with pytest.raises(AssertionError, match='not 8 digit frames e.g. 000012.npy'):
        pack_modality(str(mod_dir), str(tmp_path / 'out' / 'lidar.h5'), 'sensors', 'lidar', 20)


def test_stage_frame_holds_one_frame(tmp_path):
    run, packed = str(tmp_path / 'run'), str(tmp_path / 'packed')
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    for idx in (2, 3, 6):
        base_dir = stage_frame(packed, 'sensors/thermal', idx, stage_root=str(tmp_path))
        frame = [] if idx in HOLES else ['{:08d}.png'.format(idx)]
        assert sorted(os.listdir(base_dir)) == sorted(frame + ['errors.txt', 'info.yaml', 'timestamps.txt'])
        for name in os.listdir(base_dir):
            assert open(os.path.join(base_dir, name), 'rb').read() == open(os.path.join(run, 'sensors', 'thermal', name), 'rb').read()
    clear_staged()
    assert not os.path.exists(base_dir)


def test_from_h5_reads_the_same(tmp_path):
    run, packed = str(tmp_path / 'run'), str(tmp_path / 'packed')
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    for idx in (5, 1, 6):
        a = PointCloudTorch.from_kitti(os.path.join(run, 'sensors', 'lidar'), idx)
        b = PointCloudTorch.from_h5(packed, 'sensors/lidar', idx)
        assert a.pts.equal(b.pts) and a.features.equal(b.features)
        assert a.stamp == b.stamp and a.frame_id == b.frame_id
    clear_staged()


def test_stage_run_is_the_run_without_frames(tmp_path):
    run, packed, back = (str(tmp_path / name) for name in ('run', 'packed', 'back'))
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    staged = stage_run(packed, ['sensors/lidar', 'sensors/thermal', 'sensors/auto_command'], stage_root=str(tmp_path))
    unpack_run(packed, back)
    shutil.rmtree(os.path.join(back, 'viz'))
    for dp, _, fnames in os.walk(back):
        for fname in fnames:
            if fname[0].isdigit():
                os.remove(os.path.join(dp, fname))
    assert same_tree(staged, back)
    clear_staged()


def test_oldest_staged_run_is_dropped(tmp_path, monkeypatch):
    run = str(tmp_path / 'run')
    os.makedirs(run)
    make_run(run)
    packed = [str(tmp_path / name) for name in ('a', 'b', 'c')]
    for h5_dir in packed:
        pack_run(run, h5_dir)

    monkeypatch.setattr(h5_utils, 'MAX_STAGED_RUNS', 2)
    dirs = [stage_frame(h5_dir, 'sensors/lidar', 1, stage_root=str(tmp_path)) for h5_dir in packed[:2]]
    stage_frame(packed[0], 'sensors/lidar', 2, stage_root=str(tmp_path))  # a is now used last
    dirs.append(stage_frame(packed[2], 'sensors/lidar', 1, stage_root=str(tmp_path)))
    assert [os.path.exists(d) for d in dirs] == [True, False, True]
    clear_staged()
    assert not any(os.path.exists(d) for d in dirs)


def stage_and_get_killed(packed, stage_root):
    base_dir = stage_frame(packed, 'sensors/lidar', 1, stage_root=stage_root)
    open(os.path.join(stage_root, 'left.txt'), 'w').write(base_dir)
    os.kill(os.getpid(), signal.SIGKILL)


def test_staged_dir_of_killed_process_is_removed(tmp_path):
    run, packed = str(tmp_path / 'run'), str(tmp_path / 'packed')
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    child = multiprocessing.get_context('fork').Process(target=stage_and_get_killed, args=(packed, str(tmp_path)))
    child.start()
    child.join()
    left = open(str(tmp_path / 'left.txt')).read()
    assert os.path.exists(left)

    clear_staged()
    stage_frame(packed, 'sensors/lidar', 1, stage_root=str(tmp_path))  # first staging of a process sweeps
    assert not os.path.exists(left)
    clear_staged()


def test_pack_topics_adds_to_a_packed_run(tmp_path):
    run, packed, out, back = (str(tmp_path / name) for name in ('run', 'packed', 'out', 'back'))
    os.makedirs(run)
    make_run(run)
    pack_run(run, packed)

    # an output topic computed after packing, with a hole
    nav_dir = os.path.join(out, 'traversability', 'nav_map')
    os.makedirs(nav_dir)
    stamps = STAMPS.copy()
    stamps[2] = np.nan
    np.savetxt(os.path.join(nav_dir, 'timestamps.txt'), stamps)
    for i in range(N):
        if i != 2:
            np.save(os.path.join(nav_dir, '{:08d}.npy'.format(i)), np.full((3, 3), i, dtype=np.float32))

    pack_topics(out, packed, ['traversability/nav_map'])
    with pytest.raises(AssertionError, match='already has traversability/nav_map'):
        pack_topics(out, packed, ['traversability/nav_map'])

    unpack_run(packed, back)
    assert same_tree(os.path.join(back, 'traversability'), os.path.join(out, 'traversability'))
    shutil.rmtree(os.path.join(back, 'traversability'))
    assert same_tree(back, run)
    base_dir = stage_frame(packed, 'traversability/nav_map', 5, stage_root=str(tmp_path))
    assert (np.load(os.path.join(base_dir, '00000005.npy')) == 5).all()
    clear_staged()
