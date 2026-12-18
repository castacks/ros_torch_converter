import abc
import enum

import torch

from ros_torch_converter.h5_utils import stage_frame, stage_topic

INTERPOLATION_TYPES = set([
    'MATCH_TARGET',
    'UNCHANGED',
    'MATCH_TOPIC'
])

class TimeSpec(enum.Enum):
    """
    Enum for various data storage methods
    """
    ## placeholder
    UNDEFINED = -1

    ## store exactly one datapoint per run
    STATIC = 0

    ## store exactly one datapoint per timestep
    SYNC = 1

    ## store an arbitrary number of datapoints per timestep
    INTERP = 2

class TorchCoordinatorDataType(abc.ABC):
    """
    Interface class for TorchCoordinator datatypes (this is the only thing we want to support in the TorchCoordinator pipeline)
    """
    def __init__(self):
        self.stamp = -1.
        self.frame_id = ""

    @property
    @abc.abstractmethod
    def to_rosmsg_type(self):
        """Define input rosmsg type
        """

    @property
    @abc.abstractmethod
    def from_rosmsg_type(self):
        """Define output rosmsg type
        """

    @property
    @abc.abstractmethod
    def time_spec(self):
        """Define TimeSpec type
        """

    @abc.abstractmethod
    def rand_init(device='cpu'):
        """define how to initialize a random instance of this dtype (mostly for tests)
        (to be called as Class.rand_init())
        """
        raise NotImplementedError(
            f"rand_init() method not implemented"
        )

    @abc.abstractmethod
    def __eq__(self, other):
        """define how to check that two instances of this dtype are equal
        """
        pass

    @abc.abstractmethod
    def to_rosmsg(self):
        """define how to convert this datatype to a ros message
        """
        pass

    @abc.abstractmethod
    def from_rosmsg(msg, device):
        """define how to convert this datatype from a ros message
        """
        pass

    @abc.abstractmethod
    def to_kitti(self, base_dir, idx):
        """define how to convert this dtype to a kitti file
        """
        pass

    @abc.abstractmethod
    def from_kitti(self, base_dir, idx, device):
        """define how to convert this dtype from a kitti file

        Read the stamp first with ros_torch_converter.utils.read_frame_stamp,
        which raises at a frame the topic has no message for.
        """
        pass

    @classmethod
    def from_h5(cls, h5_dir, topic, idx, device='cpu', **kwargs):
        """
        Load one frame of a topic from a packed HDF5 run

        Args:
            h5_dir (str): dir written by h5_utils.pack_run
            topic (str): as group/name e.g. 'sensors/velodyne_1'
            idx (int): frame to load
            kwargs: see from_kitti of the datatype e.g. covariance
        Returns:
            data (cls): same as from_kitti on the KITTI dir of the run
        """
        return cls.from_kitti(stage_frame(h5_dir, topic, idx), idx, device=device, **kwargs)

    @classmethod
    def from_h5_interp(cls, h5_dir, topic, target_timestamp, device='cpu', **kwargs):
        """
        Interpolate a topic of a packed HDF5 run at any time

        Args:
            h5_dir (str): dir written by h5_utils.pack_run
            topic (str): as group/name e.g. 'super_odometry/odometry'
            target_timestamp (float): time to interpolate at
            kwargs: see from_interp of the datatype e.g. tol
        Returns:
            data (cls): same as from_interp on the KITTI dir of the run
        """
        return cls.from_interp(stage_topic(h5_dir, topic), target_timestamp, device, **kwargs)

    @abc.abstractmethod
    def to(self, device):
        """define how to move this datatype to CPU/GPU
        """
        pass

    def float(self):
        """
        Cast every float tensor of this datatype to float32

        KITTI files keep float64 for topics saved with dtype float64 e.g.
        odometry, goals, paths, poses. Consumers that run in float32 e.g.
        torch_coordinator nodes call this on what they read.
        """
        for k, v in vars(self).items():
            if torch.is_tensor(v) and v.is_floating_point():
                setattr(self, k, v.float())
        return self

    def cpu(self):
        return self.to('cpu')
    
    def cuda(self):
        return self.to('cuda')