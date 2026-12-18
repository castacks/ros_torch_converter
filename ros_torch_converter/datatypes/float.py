import os
import torch
import numpy as np

from tartandriver_utils.geometry_utils import MultiDimensionalInterpolator

from ros_torch_converter.datatypes.base import TorchCoordinatorDataType, TimeSpec, TimeSpec
from ros_torch_converter.utils import update_info_file, update_timestamp_file, read_info_file, read_frame_stamp

from std_msgs.msg import Float32

class Float32Torch(TorchCoordinatorDataType):
    """
    """
    to_rosmsg_type = Float32
    from_rosmsg_type = Float32
    time_spec = TimeSpec.INTERP

    def to_interp(base_dir, floatlist):
        data = torch.cat([x.data for x in floatlist]).reshape(-1).cpu().numpy()
        times = np.array([x.stamp for x in floatlist])

        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        np.savetxt(data_fp, data)
        np.savetxt(timestamp_fp, times)

    def from_interp(base_dir, target_timestamp, device, tol=0.5):
        data_fp = os.path.join(base_dir, 'interp_data.txt')
        timestamp_fp = os.path.join(base_dir, 'interp_timestamps.txt')

        data = np.loadtxt(data_fp).reshape(-1)
        timestamps = np.loadtxt(timestamp_fp)

        interp = MultiDimensionalInterpolator(traj=data, times=timestamps, tol=tol)
        data = interp(target_timestamp)

        out = Float32Torch.from_torch(torch.tensor(data)).to(device)
        out.stamp = target_timestamp
        out.frame_id = read_info_file(base_dir,  'frame_id')

        return out

    def __init__(self, device='cpu'):
        super().__init__()
        self.child_frame_id = ""
        self.data = torch.zeros(1, device=device)
        self.device = device
    
    def from_torch(x):
        out = Float32Torch(device=x.device)
        out.data = x
        return out

    def from_rosmsg(msg, device='cpu'):
        res = Float32Torch(device=device)
        res.data = torch.tensor([msg.data], device=device)
        return res
    
    def to_rosmsg(self):
        msg = Float32()
        msg.data = self.data.item()
        return msg
    
    def to(self, device):
        self.device = device
        self.data = self.data.to(device)
        return self

    def to_kitti(self, base_dir, idx):
        """
        note that some dtypes  should be stored as rows of a matrix
        """
        update_timestamp_file(base_dir, idx, self.stamp, file='timestamps.txt')
        update_info_file(base_dir, 'frame_id', self.frame_id)
        self.save_to_file(base_dir, idx, file='data.txt')

    def to_kitti_interp(self, base_dir, idx):
        update_timestamp_file(base_dir, idx, self.stamp, file='interp_timestamps.txt')
        update_info_file(base_dir, 'frame_id', self.frame_id)
        self.save_to_file(base_dir, idx, file='interp_data.txt')

    def save_to_file(self, base_dir, idx, file='data.txt'):
        save_fp = os.path.join(base_dir, file)
        if not os.path.exists(save_fp):
            data = float('nan') * np.ones([idx+1])
        else:
            #need to reshape for 1-row data
            data = np.loadtxt(save_fp).reshape(-1)

        if data.shape[0] < (idx+1):
            data_new = float('nan') * np.ones([idx+1])
            data_new[:data.shape[0]] = data
            data = data_new

        # cannot populate 1D data with array. Must be scalar
        data[idx] = self.data.cpu().numpy().item()

        np.savetxt(save_fp, data)

    def from_kitti(base_dir, idx, device='cpu'):
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "data.txt")

        data = np.loadtxt(fp).reshape(-1)[idx]

        out = Float32Torch(device=device)
        out.data = torch.tensor(data, device=device).float()

        out.stamp = stamp
        out.frame_id = read_info_file(base_dir,  'frame_id')

        return out
    
    def from_kitti_multi(base_dir, idxs, device='cpu'):
        fp = os.path.join(base_dir, "data.txt")

        data = np.loadtxt(fp).reshape(-1)[idxs]
        data = torch.tensor(data, device=device).float()
        stamps = read_frame_stamp(base_dir, idxs)
        frame_ids = read_info_file(base_dir,'frame_id')

        out = [Float32Torch.from_torch(x) for x in data]

        return out

    def rand_init(device='cpu'):
        out = Float32Torch(device=device)
        out.data = torch.rand(size=(), device=device)
        out.frame_id = 'random'
        out.stamp = np.random.rand()

        return out

    def __eq__(self, other):
        if self.frame_id != other.frame_id:
            return False

        if abs(self.stamp - other.stamp) > 1e-8:
            return False

        if not torch.allclose(self.data, other.data):
            return False

        return True

    def __repr__(self):
        return "Float32Torch with data {:.2f}, device {}".format(self.data.item(), self.device)