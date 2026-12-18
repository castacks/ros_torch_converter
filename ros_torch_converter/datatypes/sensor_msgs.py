import os
import numpy as np
import torch
from std_msgs.msg import Bool

from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped

from tartandriver_utils.ros_utils import stamp_to_time, time_to_stamp

from tartandriver_utils.geometry_utils import MultiDimensionalInterpolator, IMU_MASK

from ros_torch_converter.datatypes.base import TorchCoordinatorDataType, TimeSpec
from ros_torch_converter.utils import (
    update_info_file,
    update_timestamp_file,
    update_row_file,
    read_info_file,
    read_frame_stamp,
    get_torch_dtype,
)

class ImuTorch(TorchCoordinatorDataType):
    """TorchCoordinator class for IMU messages

    Attributes:
        orientation (Tensor): quaternion [x, y, z, w] [4]
        angular_velocity (Tensor): [x, y, z] in rad/s [3]
        linear_acceleration (Tensor): [x, y, z] in m/s^2 [3]
        covariance (Tensor): float64 orientation, angular velocity and linear
            acceleration covariance as in the Imu msg, each over (x, y, z).
            Empty unless asked for [3 x 3 x 3]
    """

    from_rosmsg_type = Imu
    to_rosmsg_type = Imu
    time_spec = TimeSpec.INTERP

    def to_interp(base_dir, imulist):
        ori = torch.stack([x.orientation for x in imulist], dim=0)
        angvel = torch.stack([x.angular_velocity for x in imulist], dim=0)
        linacc = torch.stack([x.linear_acceleration for x in imulist], dim=0)

        data = torch.cat([ori, angvel, linacc], dim=-1).cpu().numpy()
        times = np.array([x.stamp for x in imulist])

        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        np.savetxt(data_fp, data)
        np.savetxt(timestamp_fp, times)

        if len(imulist[0].covariance) > 0:
            covariance = torch.stack([x.covariance.flatten() for x in imulist], dim=0).cpu().numpy()
            np.savetxt(os.path.join(base_dir, 'interp_covariance.txt'), covariance)

    def from_interp(base_dir, target_timestamp, device, tol=0.5, covariance=False):
        """
        Interpolate a KITTI imu topic at any time

        Args:
            base_dir (str): topic dir e.g. <run>/sensors/novatel_imu
            target_timestamp (float): time to interpolate at
            tol (float): how far past the first / last message is allowed, in s
            covariance (bool): also interpolate interp_covariance.txt, linear
                per element between the two nearest messages
        Returns:
            out (ImuTorch): orientation [4], angular_velocity [3],
                linear_acceleration [3]
        """
        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        data = np.loadtxt(data_fp).reshape(-1, 10)
        timestamps = np.loadtxt(timestamp_fp)

        interp = MultiDimensionalInterpolator(traj=data, times=timestamps, rot_mask=IMU_MASK, tol=tol)
        data = interp(target_timestamp)

        out = ImuTorch.from_numpy(data).to(device)
        out.stamp = target_timestamp
        out.frame_id = read_info_file(base_dir,  'frame_id')

        if covariance:
            cov = np.loadtxt(os.path.join(base_dir, 'interp_covariance.txt')).reshape(-1, 27)
            cov = MultiDimensionalInterpolator(traj=cov, times=timestamps, tol=tol)(target_timestamp)
            out.covariance = torch.tensor(cov.reshape(3, 3, 3), dtype=torch.float64, device=device)

        return out

    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.orientation = None  # quaternion [x, y, z, w]
        self.angular_velocity = None  # [x, y, z]
        self.linear_acceleration = None  # [x, y, z]
        self.covariance = torch.zeros(0, 3, 3, dtype=torch.float64, device=device)
        self.stamp = 0.0
        self.frame_id = ""

    def from_rosmsg(msg, device="cpu", covariance=False):
        """
        Convert an Imu message to torch

        Args:
            msg (Imu): message to convert
            covariance (bool): keep the msg covariances. Only for topics that
                fill them e.g. novatel orientation. gq7 holds a constant 0.01
        Returns:
            res (ImuTorch): orientation [4], angular_velocity [3],
                linear_acceleration [3]
        """
        res = ImuTorch(device)
        res.orientation = torch.tensor(
            [
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w,
            ],
            device=device,
            dtype=torch.float32,
        )
        res.angular_velocity = torch.tensor(
            [
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ],
            device=device,
            dtype=torch.float32,
        )
        res.linear_acceleration = torch.tensor(
            [
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z,
            ],
            device=device,
            dtype=torch.float32,
        )
        if covariance:
            cov = np.stack([msg.orientation_covariance, msg.angular_velocity_covariance, msg.linear_acceleration_covariance])
            res.covariance = torch.tensor(cov.reshape(3, 3, 3), dtype=torch.float64, device=device)

        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res
    
    def from_numpy(data, device='cpu'):
        out = ImuTorch()
        out.orientation = torch.tensor(data[:4], dtype=torch.float32, device=device)
        out.angular_velocity = torch.tensor(data[4:7], dtype=torch.float32, device=device)
        out.linear_acceleration = torch.tensor(data[7:10], dtype=torch.float32, device=device)
        return out

    def to_kitti(self, base_dir, idx):
        """
        Save IMU data in a single data.txt file (like odometry)
        Each row: [qx, qy, qz, qw, wx, wy, wz, ax, ay, az] orientation, angular, linear
        """
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, "frame_id", self.frame_id)
        self.save_to_file(base_dir, idx, file='data.txt')
        if len(self.covariance) > 0:
            update_row_file(os.path.join(base_dir, 'covariance.txt'), idx, self.covariance.flatten().cpu().numpy())

    def to_kitti_interp(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp, file='interp_timestamps.txt')
        update_info_file(base_dir, 'frame_id', self.frame_id)
        self.save_to_file(base_dir, idx, file='interp_data.txt')

    def save_to_file(self, base_dir, idx, file='data.txt'):
        data = torch.cat([self.orientation, self.angular_velocity, self.linear_acceleration])
        update_row_file(os.path.join(base_dir, file), idx, data.cpu().numpy())

    def from_kitti(base_dir, idx, device="cpu", covariance=False):
        """
        Read one frame of a KITTI imu topic

        Args:
            base_dir (str): topic dir e.g. <run>/sensors/novatel_imu
            idx (int): frame to read
            covariance (bool): also read covariance.txt
        Returns:
            res (ImuTorch): orientation [4], angular_velocity [3],
                linear_acceleration [3]
        """
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "data.txt")
        data = np.loadtxt(fp).reshape(-1, 10)[idx]
        data = torch.tensor(data, device=device, dtype=torch.float32)

        res = ImuTorch(device=device)
        res.orientation = data[:4]
        res.angular_velocity = data[4:7]
        res.linear_acceleration = data[7:10]
        res.stamp = stamp
        res.frame_id = read_info_file(base_dir, 'frame_id')

        if covariance:
            cov = np.loadtxt(os.path.join(base_dir, 'covariance.txt')).reshape(-1, 3, 3, 3)[idx]
            res.covariance = torch.tensor(cov, dtype=torch.float64, device=device)

        return res

    def to_rosmsg(self):
        msg = Imu()
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id
        msg.orientation.x = float(self.orientation[0])
        msg.orientation.y = float(self.orientation[1])
        msg.orientation.z = float(self.orientation[2])
        msg.orientation.w = float(self.orientation[3])
        msg.angular_velocity.x = float(self.angular_velocity[0])
        msg.angular_velocity.y = float(self.angular_velocity[1])
        msg.angular_velocity.z = float(self.angular_velocity[2])
        msg.linear_acceleration.x = float(self.linear_acceleration[0])
        msg.linear_acceleration.y = float(self.linear_acceleration[1])
        msg.linear_acceleration.z = float(self.linear_acceleration[2])

        if len(self.covariance) > 0:
            msg.orientation_covariance = self.covariance[0].flatten().cpu().numpy()
            msg.angular_velocity_covariance = self.covariance[1].flatten().cpu().numpy()
            msg.linear_acceleration_covariance = self.covariance[2].flatten().cpu().numpy()

        return msg

    def to(self, device):
        self.device = device
        self.orientation = self.orientation.to(device)
        self.angular_velocity = self.angular_velocity.to(device)
        self.linear_acceleration = self.linear_acceleration.to(device)
        self.covariance = self.covariance.to(device)
        return self

    def __eq__(self, other):
        if not isinstance(other, ImuTorch):
            return False
        if abs(self.stamp - other.stamp) > 1e-8:
            return False
        if self.frame_id != other.frame_id:
            return False
        if self.covariance.shape != other.covariance.shape or not torch.allclose(self.covariance, other.covariance):
            return False
        return (
            torch.allclose(self.orientation, other.orientation)
            and torch.allclose(self.angular_velocity, other.angular_velocity)
            and torch.allclose(self.linear_acceleration, other.linear_acceleration)
        )

    def rand_init(device="cpu"):
        res = ImuTorch(device=device)
        res.orientation = torch.randn(4, device=device)
        res.orientation = res.orientation / torch.norm(res.orientation)  # normalize
        res.angular_velocity = torch.randn(3, device=device)
        res.linear_acceleration = torch.randn(3, device=device)
        res.stamp = np.random.rand()
        res.frame_id = "random"
        return res


class NavSatFixTorch(TorchCoordinatorDataType):
    """TorchCoordinator class for NavSatFix (GPS) messages"""

    from_rosmsg_type = NavSatFix
    to_rosmsg_type = NavSatFix
    time_spec = TimeSpec.INTERP

    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.latitude = 0.0
        self.longitude = 0.0
        self.altitude = 0.0
        self.stamp = 0.0
        self.frame_id = ""

    def from_rosmsg(msg, device="cpu"):
        res = NavSatFixTorch(device)
        res.latitude = msg.latitude
        res.longitude = msg.longitude
        res.altitude = msg.altitude
        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, "frame_id", self.frame_id)

        save_fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = np.array([self.latitude, self.longitude, self.altitude])
        np.savetxt(save_fp, data)

    def from_kitti(base_dir, idx, device="cpu"):
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = np.loadtxt(fp)

        res = NavSatFixTorch(device=device)
        res.latitude = data[0]
        res.longitude = data[1]
        res.altitude = data[2]
        res.stamp = stamp
        res.frame_id = read_info_file(base_dir, 'frame_id')
        return res

    def to_rosmsg(self):
        msg = NavSatFix()
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id
        msg.latitude = self.latitude
        msg.longitude = self.longitude
        msg.altitude = self.altitude
        return msg

    def to(self, device):
        self.device = device
        return self

    def __eq__(self, other):
        if not isinstance(other, NavSatFixTorch):
            return False
        if abs(self.stamp - other.stamp) > 1e-8:
            return False
        if self.frame_id != other.frame_id:
            return False
        return (
            abs(self.latitude - other.latitude) < 1e-8
            and abs(self.longitude - other.longitude) < 1e-8
            and abs(self.altitude - other.altitude) < 1e-8
        )

    def rand_init(device="cpu"):
        res = NavSatFixTorch(device=device)
        res.latitude = np.random.uniform(-90, 90)
        res.longitude = np.random.uniform(-180, 180)
        res.altitude = np.random.uniform(-100, 5000)
        res.stamp = np.random.rand()
        res.frame_id = "random"
        return res


class PoseWithCovarianceTorch(TorchCoordinatorDataType):
    """TorchCoordinator class for PoseWithCovarianceStamped messages"""

    from_rosmsg_type = PoseWithCovarianceStamped
    to_rosmsg_type = PoseWithCovarianceStamped
    time_spec = TimeSpec.INTERP

    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.position = None  # [x, y, z]
        self.orientation = None  # quaternion [x, y, z, w]
        self.stamp = 0.0
        self.frame_id = ""

    def from_rosmsg(msg, device="cpu", dtype=torch.float32):
        """
        Convert a PoseWithCovarianceStamped message to a pose

        Args:
            msg (PoseWithCovarianceStamped): message to convert
            dtype (str | torch.dtype): 'float64' keeps positions in a global
                frame exact, float32 steps by 0.5 m at 4.48e6 m
        Returns:
            res (PoseWithCovarianceTorch): position [3], orientation [4]
        """
        res = PoseWithCovarianceTorch(device)
        dtype = get_torch_dtype(dtype)
        res.position = torch.tensor(
            [
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                msg.pose.pose.position.z,
            ],
            device=device,
            dtype=dtype,
        )
        res.orientation = torch.tensor(
            [
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w,
            ],
            device=device,
            dtype=dtype,
        )
        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, "frame_id", self.frame_id)

        save_fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = torch.cat([self.position, self.orientation])
        np.savetxt(save_fp, data.cpu().numpy())

    def from_kitti(base_dir, idx, device="cpu"):
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = torch.tensor(np.loadtxt(fp), device=device, dtype=torch.float64)

        res = PoseWithCovarianceTorch(device=device)
        res.position = data[:3]
        res.orientation = data[3:7]
        res.stamp = stamp
        res.frame_id = read_info_file(base_dir, 'frame_id')
        return res

    def to_rosmsg(self):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id
        msg.pose.pose.position.x = float(self.position[0])
        msg.pose.pose.position.y = float(self.position[1])
        msg.pose.pose.position.z = float(self.position[2])
        msg.pose.pose.orientation.x = float(self.orientation[0])
        msg.pose.pose.orientation.y = float(self.orientation[1])
        msg.pose.pose.orientation.z = float(self.orientation[2])
        msg.pose.pose.orientation.w = float(self.orientation[3])
        return msg

    def to(self, device):
        self.device = device
        self.position = self.position.to(device)
        self.orientation = self.orientation.to(device)
        return self

    def __eq__(self, other):
        if not isinstance(other, PoseWithCovarianceTorch):
            return False
        if abs(self.stamp - other.stamp) > 1e-8:
            return False
        if self.frame_id != other.frame_id:
            return False
        return torch.allclose(self.position, other.position) and torch.allclose(
            self.orientation, other.orientation
        )

    def rand_init(device="cpu"):
        res = PoseWithCovarianceTorch(device=device)
        res.position = torch.randn(3, dtype=torch.float64, device=device)
        res.orientation = torch.randn(4, dtype=torch.float64, device=device)
        res.orientation = res.orientation / torch.norm(res.orientation)  # normalize
        res.stamp = np.random.rand()
        res.frame_id = "random"
        return res


class TwistTorch(TorchCoordinatorDataType):
    """TorchCoordinator class for TwistStamped messages"""

    from_rosmsg_type = TwistStamped
    to_rosmsg_type = TwistStamped
    time_spec = TimeSpec.INTERP

    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.linear = None  # [x, y, z]
        self.angular = None  # [x, y, z]
        self.stamp = 0.0
        self.frame_id = ""

    def from_rosmsg(msg, device="cpu"):
        res = TwistTorch(device)
        res.linear = torch.tensor(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            device=device,
            dtype=torch.float32,
        )
        res.angular = torch.tensor(
            [msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z],
            device=device,
            dtype=torch.float32,
        )
        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, "frame_id", self.frame_id)

        save_fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = torch.cat([self.linear, self.angular])
        np.savetxt(save_fp, data.cpu().numpy())

    def from_kitti(base_dir, idx, device="cpu"):
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "{:08d}.txt".format(idx))
        data = torch.tensor(np.loadtxt(fp), device=device, dtype=torch.float32)

        res = TwistTorch(device=device)
        res.linear = data[:3]
        res.angular = data[3:6]
        res.stamp = stamp
        res.frame_id = read_info_file(base_dir, 'frame_id')
        return res

    def to_rosmsg(self):
        msg = TwistStamped()
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id
        msg.twist.linear.x = float(self.linear[0])
        msg.twist.linear.y = float(self.linear[1])
        msg.twist.linear.z = float(self.linear[2])
        msg.twist.angular.x = float(self.angular[0])
        msg.twist.angular.y = float(self.angular[1])
        msg.twist.angular.z = float(self.angular[2])
        return msg

    def to(self, device):
        self.device = device
        self.linear = self.linear.to(device)
        self.angular = self.angular.to(device)
        return self

    def __eq__(self, other):
        if not isinstance(other, TwistTorch):
            return False
        if abs(self.stamp - other.stamp) > 1e-8:
            return False
        if self.frame_id != other.frame_id:
            return False
        return torch.allclose(self.linear, other.linear) and torch.allclose(
            self.angular, other.angular
        )

    def rand_init(device="cpu"):
        res = TwistTorch(device=device)
        res.linear = torch.randn(3, device=device)
        res.angular = torch.randn(3, device=device)
        res.stamp = np.random.rand()
        res.frame_id = "random"
        return res

class FFCStatusTorch(TorchCoordinatorDataType):
    from_rosmsg_type = Bool
    to_rosmsg_type = Bool
    time_spec = TimeSpec.SYNC

    def __init__(self, status, stamp, frame_id, device='cpu'):
        self.status = status
        self.stamp = stamp
        self.frame_id = frame_id
        self.device = device

    @classmethod
    def from_rosmsg(cls, msg, device="cpu", **kwargs):
        if hasattr(msg, "header"):
            stamp = stamp_to_time(msg.header.stamp)
            frame_id = msg.header.frame_id
        else:
            stamp = 0.0
            frame_id = ""

        status = 1 if msg.data else 0

        return cls(status, stamp, frame_id)

    @classmethod
    def from_kitti(cls, base_dir, idx, device="cpu"):
        stamp = read_frame_stamp(base_dir, idx)
        data_file = os.path.join(base_dir, "data.txt")
        if os.path.exists(data_file):
            data = np.loadtxt(data_file)
            if data.ndim == 0:
                data = np.array([data])
            status = int(data[idx]) if idx < len(data) else -1
        else:
            status = -1
        
        
        frame_id = read_info_file(base_dir, 'frame_id')

        return cls(status, stamp, frame_id)

    def to_kitti(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, 'frame_id', self.frame_id)
        self.save_to_file(base_dir, idx, file='data.txt')

    def save_to_file(self, base_dir, idx, file='data.txt'):
        update_row_file(os.path.join(base_dir, file), idx, np.array([float(self.status)]))

    def rand_init(device="cpu"):
        status = torch.tensor(np.random.choice([0, 1]), device=device)
        stamp = np.random.rand()
        frame_id = "random"
        res = FFCStatusTorch(status, stamp, frame_id, device=device)
        return res
    
    def __eq__(self, other):
        if not isinstance(other, FFCStatusTorch):
            return False
        if abs(self.stamp - other.stamp) > 1e-8:
            return False
        if self.frame_id != other.frame_id:
            return False
        return torch.all(self.status == other.status)

    def to_rosmsg(self):
        msg = Bool()
        msg.data = bool(self.status)
        return msg

    def to(self, device):
        self.device = device
        if torch.is_tensor(self.status):
            self.status = self.status.to(device)
        return self

    def __repr__(self):
        return f"FFCStatusTorch(status={self.status}, stamp={self.stamp:.3f})"