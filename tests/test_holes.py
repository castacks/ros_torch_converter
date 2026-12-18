"""
Holes of a KITTI topic: at a frame with no message every datatype's from_kitti
raises the same error, on exactly the frames valid_frame_mask masks out. Also the
float32 cast of what the float64 topics read back.

The run tests read converted runs under $KITTI_HOLE_RUNS and skip without them.
"""
import os

import numpy as np
import pytest
import torch

from ros_torch_converter.converter import str_to_cvt_class
from ros_torch_converter.utils import valid_frame_mask, update_timestamp_file, pad_remaining_rows
from tartandriver_utils.os_utils import load_yaml

FLOAT64_TYPES = ['OdomRBState', 'GoalArray', 'Path', 'PoseWithCovarianceStamped']

RUNS_DIR = os.environ.get('KITTI_HOLE_RUNS', '/home/tartandriver/workspace/datasets/data_factory_opt')
CONFIG = os.path.expandvars('$TARTANDRIVER_HOME/src/core/ros_torch_converter/config/kitti_config/generate_dataset.yaml')
# holes per topic, from docs/testing.md of data_factory
RUN_HOLES = {
    '20260212/teleop/25_gupta_4': {'sensors/thermal_right': 997, 'sensors/gq7_rtk_odometry': 352},
    '20250507/rr_demo_lap_9': {'sensors/thermal_right': 140, 'controls/auto_command': 94, 'autonomy/waypoints_gps': 25},
    '20241204/teleop_to_start_fig8': {'controls/teleop_command': 2, 'controls/auto_command': 1},
}


def write_topic(run_dir: str, name: str, hole: int = 1, n_frames: int = 3) -> str:
    """
    Write a run with one topic of random frames and one hole

    Args:
        run_dir (str): run dir to fill
        name (str): datatype e.g. 'OdomRBState'
        hole (int): frame left without a message
        n_frames (int): frames of the run
    Returns:
        base_dir (str): topic dir <run_dir>/group/<name>
    """
    base_dir = os.path.join(run_dir, 'group', name)
    os.makedirs(base_dir)
    np.savetxt(os.path.join(run_dir, 'target_timestamps.txt'), 100. + 0.1 * np.arange(n_frames))
    for idx in [i for i in range(n_frames) if i != hole]:
        str_to_cvt_class[name].rand_init().to_kitti(base_dir, idx)

    # the converter leaves nan at a frame it has no message for
    stamps = np.loadtxt(os.path.join(base_dir, 'timestamps.txt'))
    stamps[hole] = np.nan
    np.savetxt(os.path.join(base_dir, 'timestamps.txt'), stamps)
    return base_dir


@pytest.mark.parametrize('name', list(str_to_cvt_class))
def test_from_kitti_raises_at_hole(name, tmp_path):
    """from_kitti loads the frames valid_frame_mask keeps and raises on the rest"""
    base_dir = write_topic(str(tmp_path), name)
    valid = valid_frame_mask(str(tmp_path), [f'group/{name}'])
    assert valid.tolist() == [True, False, True]

    for idx in range(3):
        if valid[idx]:
            assert np.isfinite(str_to_cvt_class[name].from_kitti(base_dir, idx).stamp)
        else:
            with pytest.raises(AssertionError, match=f'has no message at frame {idx}'):
                str_to_cvt_class[name].from_kitti(base_dir, idx)


@pytest.mark.parametrize('name', list(str_to_cvt_class))
def test_float_casts_to_float32(name):
    """float() leaves no float64 tensor and keeps the other tensors' dtype"""
    data = str_to_cvt_class[name].rand_init()
    before = {k: v.dtype for k, v in vars(data).items() if torch.is_tensor(v)}

    out = data.float()

    assert out is data
    for k, dtype in before.items():
        assert getattr(data, k).dtype == (torch.float32 if dtype.is_floating_point else dtype), k


@pytest.mark.parametrize('name', FLOAT64_TYPES)
def test_float64_reader_casts(name, tmp_path):
    """A float64 topic reads back float64, and float() is its float32 cast"""
    base_dir = write_topic(str(tmp_path), name)
    data = str_to_cvt_class[name].from_kitti(base_dir, 0)
    read = {k: v.clone() for k, v in vars(data).items() if torch.is_tensor(v) and v.dtype == torch.float64}
    assert read, f'{name} read no float64 tensor'

    data.float()

    for k, v in read.items():
        assert getattr(data, k).dtype == torch.float32
        assert torch.equal(getattr(data, k), v.to(torch.float32)), k


@pytest.mark.parametrize('run', list(RUN_HOLES))
def test_run_holes(run):
    """On a converted run, every topic's from_kitti agrees with valid_frame_mask"""
    run_dir = os.path.join(RUNS_DIR, run)
    if not os.path.exists(run_dir):
        pytest.skip(f'{run_dir} not on this machine, is $KITTI_HOLE_RUNS set?')

    topics = {f"{t['group']}/{t['name']}": t['type'] for t in load_yaml(CONFIG)['topics']}
    topics = {k: v for k, v in topics.items() if os.path.exists(os.path.join(run_dir, k, 'timestamps.txt'))}
    n_holes = {k: int((~valid_frame_mask(run_dir, [k])).sum()) for k in topics}
    for topic, expected in RUN_HOLES[run].items():
        assert n_holes[topic] == expected, f'{topic} has {n_holes[topic]} holes, expected {expected}'

    checked = {}
    for topic, name in topics.items():
        valid = valid_frame_mask(run_dir, [topic])
        if valid.all():
            continue
        base_dir = os.path.join(run_dir, topic)
        hole, frame = int(np.argmin(valid)), int(np.argmax(valid))
        with pytest.raises(AssertionError, match=f'has no message at frame {hole}'):
            str_to_cvt_class[name].from_kitti(base_dir, hole)
        assert np.isfinite(str_to_cvt_class[name].from_kitti(base_dir, frame).stamp)
        checked[topic] = f'{name}, {n_holes[topic]} holes'
    print(f'\n{run}: ' + '; '.join(f'{k} ({v})' for k, v in checked.items()))
    assert set(RUN_HOLES[run]) <= set(checked)


def test_frames_not_written_are_holes(tmp_path):
    """A topic written for frames 3 and 5 of 8 is valid on those two only"""
    run_dir = str(tmp_path)
    np.savetxt(os.path.join(run_dir, 'target_timestamps.txt'), np.arange(8.))
    base_dir = os.path.join(run_dir, 'mapping', 'bev_map')
    os.makedirs(base_dir)

    for idx in [3, 5]:
        update_timestamp_file(base_dir, idx, float(idx))
    pad_remaining_rows(os.path.join(base_dir, 'timestamps.txt'), 8)

    stamps = np.loadtxt(os.path.join(base_dir, 'timestamps.txt'))
    assert stamps.shape == (8,)
    assert np.flatnonzero(valid_frame_mask(run_dir, ['mapping/bev_map'])).tolist() == [3, 5]
