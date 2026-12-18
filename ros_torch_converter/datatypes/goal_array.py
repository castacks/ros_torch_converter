import os
import torch
import numpy as np

from ros_torch_converter.datatypes.base import TorchCoordinatorDataType, TimeSpec
from ros_torch_converter.utils import update_info_file, update_timestamp_file, read_info_file, read_frame_stamp, get_torch_dtype

from geometry_msgs.msg import PoseArray, Pose, Point

from tartandriver_utils.ros_utils import stamp_to_time, time_to_stamp

class GoalArrayTorch(TorchCoordinatorDataType):
    """
    Set of xyz coordinate goals

    Attributes:
        goals (Tensor): xyz in frame_id [N x 3]
    """
    to_rosmsg_type = PoseArray
    from_rosmsg_type = PoseArray
    time_spec = TimeSpec.SYNC

    def __init__(self, device='cpu'):
        super().__init__()
        self.goals = torch.zeros(0, 3, device=device)
        self.device = device
    
    def from_torch(goals):
        gat = GoalArrayTorch(device=goals.device)
        gat.goals = goals
        return gat

    def from_rosmsg(msg, device='cpu', dtype=torch.float):
        """
        Convert a PoseArray message to goals

        Args:
            msg (PoseArray): message to convert
            dtype (str | torch.dtype): 'float64' keeps goals in a global frame
                exact e.g. /next_waypoints/gps at 4.48e6 m, where float32
                steps by 0.5 m
        Returns:
            res (GoalArrayTorch): goals [N x 3]
        """
        res = GoalArrayTorch(device)
        dtype = get_torch_dtype(dtype)
        res.goals = res.goals.to(dtype)

        for pose in msg.poses:
            new_goal = torch.tensor([
                pose.position.x,
                pose.position.y,
                pose.position.z
            ], 
            device=res.device, dtype=dtype).reshape(1, 3)

            res.goals = torch.cat([res.goals, new_goal], dim=0)

        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res
    
    def to_rosmsg(self):
        poses = []
        for goal in self.goals:
            pt = Point(
                x=goal[0].item(),
                y=goal[1].item(),
                z=goal[2].item(),
            )
            pose = Pose(position=pt)
            poses.append(pose)

        msg = PoseArray(poses=poses)
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id

        return msg

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, 'frame_id', self.frame_id)

        save_fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        np.savetxt(save_fp, self.goals.cpu().numpy())

    def from_kitti(base_dir, idx, device='cpu'):
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = np.loadtxt(fp)
        data = torch.tensor(data, dtype=torch.float64, device=device)

        gat = GoalArrayTorch.from_torch(data)
        
        gat.stamp = stamp
        gat.frame_id = read_info_file(base_dir,  'frame_id')

        return gat
    
    def rand_init(device='cpu'):
        goals = torch.rand(10, 3, dtype=torch.float64, device=device)
        gat = GoalArrayTorch.from_torch(goals)

        gat.frame_id = 'random'
        gat.stamp = np.random.rand()

        return gat

    def __eq__(self, other):
        if self.frame_id != other.frame_id:
            return False

        if abs(self.stamp - other.stamp) > 1e-8:
            return False

        if not torch.allclose(self.goals, other.goals):
            return False

        return True

    def to(self, device):
        self.device = device
        self.goals = self.goals.to(device)
        return self

    def __repr__(self):
        return "GoalArrayTorch with shape {}, device {}".format(self.goals.shape, self.device)