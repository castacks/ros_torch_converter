import os
import torch
import numpy as np

from scipy.spatial.transform import Rotation as R

from tartandriver_utils.geometry_utils import TrajectoryInterpolator, MultiDimensionalInterpolator

from ros_torch_converter.datatypes.base import TorchCoordinatorDataType, TimeSpec
from ros_torch_converter.utils import update_info_file, update_timestamp_file, update_row_file, read_info_file, read_frame_stamp, get_torch_dtype

from nav_msgs.msg import Odometry

from tartandriver_utils.ros_utils import stamp_to_time, time_to_stamp

class OdomRBStateTorch(TorchCoordinatorDataType):
    """state as [x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]

    Attributes:
        state (Tensor): rigid body state [13]
        covariance (Tensor): float64 pose and twist covariance as in the
            Odometry msg, each over (x, y, z, rot x, rot y, rot z). Empty
            unless asked for [2 x 6 x 6]
    """
    to_rosmsg_type = Odometry
    from_rosmsg_type = Odometry
    time_spec = TimeSpec.INTERP
    
    ##for now all interpolables have a few extra interfaces
    def to_interp(base_dir, cmdlist):
        data = torch.stack([x.state for x in cmdlist], dim=0).cpu().numpy()
        times = np.array([x.stamp for x in cmdlist])

        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        np.savetxt(data_fp, data)
        np.savetxt(timestamp_fp, times)

        if len(cmdlist[0].covariance) > 0:
            covariance = torch.stack([x.covariance.flatten() for x in cmdlist], dim=0).cpu().numpy()
            np.savetxt(os.path.join(base_dir, 'interp_covariance.txt'), covariance)
    
    def from_interp(base_dir, target_timestamp, device, tol=0.5, covariance=False):
        """
        Interpolate a KITTI odometry topic at any time

        Args:
            base_dir (str): topic dir e.g. <run>/sensors/novatel_gps_odom
            target_timestamp (float): time to interpolate at
            tol (float): how far past the first / last message is allowed, in s
            covariance (bool): also interpolate interp_covariance.txt, linear
                per element between the two nearest messages
        Returns:
            out (OdomRBStateTorch): float64 state [13]
        """
        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        data = np.loadtxt(data_fp).reshape(-1, 13)
        timestamps = np.loadtxt(timestamp_fp)

        interp = TrajectoryInterpolator(traj=data, times=timestamps, tol=tol)
        data = interp(target_timestamp)

        child_frame_id = read_info_file(base_dir,  'child_frame_id')
        out = OdomRBStateTorch.from_torch(torch.tensor(data, dtype=torch.float64, device=device), child_frame_id)
        out.stamp = target_timestamp
        out.frame_id = read_info_file(base_dir,  'frame_id')

        if covariance:
            cov = np.loadtxt(os.path.join(base_dir, 'interp_covariance.txt')).reshape(-1, 72)
            cov = MultiDimensionalInterpolator(traj=cov, times=timestamps, tol=tol)(target_timestamp)
            out.covariance = torch.tensor(cov.reshape(2, 6, 6), dtype=torch.float64, device=device)

        return out

    def __init__(self, device='cpu'):
        super().__init__()
        self.child_frame_id = ""
        self.state = torch.zeros(13, device=device)
        self.covariance = torch.zeros(0, 6, 6, dtype=torch.float64, device=device)
        self.device = device

    def from_rosmsg(msg, device='cpu', dtype=torch.float, covariance=False):
        """
        Convert an Odometry message to a rigid body state

        Args:
            msg (Odometry): message to convert
            dtype (str | torch.dtype): 'float64' keeps positions in a global frame
                exact e.g. 4479766.171, float32 rounds them to a 0.25-0.5 m grid
            covariance (bool): keep the msg covariances. Only for topics that
                fill them e.g. novatel, gq7. Super odometry does not
        Returns:
            res (OdomRBStateTorch): state [13]
        """
        res = OdomRBStateTorch(device=device)
        dtype = get_torch_dtype(dtype)

        res.state = torch.tensor([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z,
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z,
            msg.twist.twist.angular.x,
            msg.twist.twist.angular.y,
            msg.twist.twist.angular.z
        ], device=device, dtype=dtype)

        if covariance:
            cov = np.stack([msg.pose.covariance, msg.twist.covariance]).reshape(2, 6, 6)
            res.covariance = torch.tensor(cov, dtype=torch.float64, device=device)

        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        res.child_frame_id = msg.child_frame_id
        return res

    def from_numpy(data, child_frame_id, device='cpu'):
        return OdomRBStateTorch.from_torch(torch.tensor(data, dtype=torch.float, device=device), child_frame_id)

    def from_torch(data, child_frame_id):
        res = OdomRBStateTorch(device=data.device)
        res.state = data
        res.child_frame_id = child_frame_id

        return res

    def to_rosmsg(self):
        msg = Odometry()
        msg.header.stamp = time_to_stamp(self.time)
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.child_frame_id

        msg.pose.pose.position.x = self.state[0].item()
        msg.pose.pose.position.y = self.state[1].item()
        msg.pose.pose.position.z = self.state[2].item()

        msg.pose.pose.orientation.x = self.state[3].item()
        msg.pose.pose.orientation.y = self.state[4].item()
        msg.pose.pose.orientation.z = self.state[5].item()
        msg.pose.pose.orientation.w = self.state[6].item()

        msg.twist.twist.linear.x = self.state[7].item()
        msg.twist.twist.linear.y = self.state[8].item()
        msg.twist.twist.linear.z = self.state[9].item()

        msg.twist.twist.angular.x = self.state[10].item()
        msg.twist.twist.angular.y = self.state[11].item()
        msg.twist.twist.angular.z = self.state[12].item()

        if len(self.covariance) > 0:
            msg.pose.covariance = self.covariance[0].flatten().cpu().numpy()
            msg.twist.covariance = self.covariance[1].flatten().cpu().numpy()

        return msg

    def to(self, device):
        self.device = device
        self.state = self.state.to(device)
        self.covariance = self.covariance.to(device)
        return self

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp, file='timestamps.txt')
        update_info_file(base_dir, 'frame_id', self.frame_id)
        update_info_file(base_dir, 'child_frame_id', self.child_frame_id)
        self.save_to_file(base_dir, idx, file='data.txt')
        if len(self.covariance) > 0:
            update_row_file(os.path.join(base_dir, 'covariance.txt'), idx, self.covariance.flatten().cpu().numpy())

    def to_kitti_interp(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp, file='interp_timestamps.txt')
        update_info_file(base_dir, 'frame_id', self.frame_id)
        update_info_file(base_dir, 'child_frame_id', self.child_frame_id)
        self.save_to_file(base_dir, idx, file='interp_data.txt')

    def save_to_file(self, base_dir, idx, file='data.txt'):
        update_row_file(os.path.join(base_dir, file), idx, self.state.cpu().numpy())

    def from_kitti(base_dir, idx, device='cpu', covariance=False):
        """
        Read one frame of a KITTI odometry topic

        Args:
            base_dir (str): topic dir e.g. <run>/sensors/novatel_gps_odom
            idx (int): frame to read
            covariance (bool): also read covariance.txt
        Returns:
            rbst (OdomRBStateTorch): float64 state [13]
        """
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "data.txt")
        state = np.loadtxt(fp).reshape(-1, 13)[idx]
        state = torch.tensor(state, dtype=torch.float64, device=device)

        child_frame_id = read_info_file(base_dir, 'child_frame_id')

        rbst = OdomRBStateTorch.from_torch(state, child_frame_id)

        rbst.stamp = stamp
        rbst.frame_id = read_info_file(base_dir, 'frame_id')

        if covariance:
            cov = np.loadtxt(os.path.join(base_dir, 'covariance.txt')).reshape(-1, 2, 6, 6)[idx]
            rbst.covariance = torch.tensor(cov, dtype=torch.float64, device=device)

        return rbst
    
    def from_kitti_multi(base_dir, idxs, device='cpu'):
        fp = os.path.join(base_dir, "data.txt")
        states = np.loadtxt(fp).reshape(-1, 13)[idxs]
        states = torch.tensor(states, dtype=torch.float64, device=device)

        stamps = read_frame_stamp(base_dir, idxs)
        frame_id = read_info_file(base_dir, 'frame_id')
        child_frame_id = read_info_file(base_dir, 'child_frame_id')

        rbsts = [OdomRBStateTorch.from_torch(state, child_frame_id) for state in states]

        return rbsts

    def rand_init(device='cpu'):
        x = torch.rand(13, dtype=torch.float64)

        angs = np.random.rand(3) * 2*np.pi
        q = R.from_euler('xyz', angs).as_quat()
        q = torch.tensor(q, dtype=torch.float64, device=device)
        x[3:7] = q

        rbst = OdomRBStateTorch.from_torch(x, 'random_child')
        rbst.frame_id = 'random'
        rbst.stamp = np.random.rand()

        return rbst

    def __eq__(self, other):
        if self.frame_id != other.frame_id:
            return False

        if self.child_frame_id != other.child_frame_id:
            return False

        if abs(self.stamp - other.stamp) > 1e-8:
            return False

        if not torch.allclose(self.state, other.state):
            return False

        if self.covariance.shape != other.covariance.shape or not torch.allclose(self.covariance, other.covariance):
            return False

        return True

    def __repr__(self):
        return "OdomRBStateTorch from {} to {} with x:\n{} (time = {:.2f}, device = {})".format(self.frame_id, self.child_frame_id, self.state.cpu().numpy().round(4), self.stamp, self.device)
    