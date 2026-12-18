import os
import h5py
import yaml
import array
import torch
import warnings
import ros2_numpy
import numpy as np

from sensor_msgs.msg import PointCloud2, PointField

from tartandriver_utils.os_utils import load_yaml, save_yaml
from tartandriver_utils.ros_utils import stamp_to_time, time_to_stamp

from physics_atv_visual_mapping.feature_key_list import FeatureKeyList

from ros_torch_converter.datatypes.base import TorchCoordinatorDataType, TimeSpec
from ros_torch_converter.utils import update_info_file, update_timestamp_file, read_info_file, read_frame_stamp, read_pointcloud2_fields

XYZ_KEYS = FeatureKeyList(label=['x', 'y', 'z'], metainfo=['raw'] * 3)
RGB_KEYS = FeatureKeyList(label=['r', 'g', 'b'], metainfo=['raw'] * 3)

# backwards compatability. columns of clouds saved without feature_keys in info.yaml, by column count
UNNAMED_COLUMNS = {
    3: XYZ_KEYS,
    4: XYZ_KEYS + FeatureKeyList(label=['time'], metainfo=['ros']),
    6: XYZ_KEYS + RGB_KEYS,
}

class PointCloudTorch(TorchCoordinatorDataType):
    """
    Pointcloud as xyz, with optional per-point features (fields)

    Attributes:
        pts (Tensor): xyz [N x 3]
        features (Tensor): anything else each point carries e.g. the time,
            intensity, ring fields of a velodyne msg, or r, g, b in 0-1.
            Empty if the cloud has none [N x F]
        feature_keys (FeatureKeyList): name and source of each column of
            features e.g. label ['time'], metainfo ['ros']
    """
    to_rosmsg_type = PointCloud2
    from_rosmsg_type = PointCloud2
    time_spec = TimeSpec.SYNC

    def __init__(self, device):
        super().__init__()
        self.pts = torch.zeros(0, 3, device=device)
        self.features = torch.zeros(0, 0, device=device)
        self.feature_keys = FeatureKeyList(label=[], metainfo=[])
        self.device = device

    def clone(self):
        out = PointCloudTorch(device=self.device)
        out.pts = self.pts.clone()
        out.features = self.features.clone()
        out.feature_keys = self.feature_keys
        out.stamp = self.stamp
        out.frame_id = self.frame_id
        return out

    def apply_mask(self, mask):
        if len(self.feature_keys) == 0:
            return PointCloudTorch.from_torch(pts=self.pts[mask])

        return PointCloudTorch.from_torch(
            pts=self.pts[mask],
            features=self.features[mask],
            feature_keys=self.feature_keys
        )
    
    def from_rosmsg(msg, device='cpu', fields=['x', 'y', 'z']):
        """
        Convert a PointCloud2 message to a pointcloud

        Args:
            msg (PointCloud2): message to convert
            fields (List[str]): msg fields to keep. x, y, z then any others,
                which become the features e.g. ['x', 'y', 'z', 'time'],
                ['x', 'y', 'z', 'intensity', 'ring', 'time']
        Returns:
            res (PointCloudTorch): pts [N x 3], features [N x len(fields) - 3]
        """
        assert list(fields[:3]) == XYZ_KEYS.label, f"Expected fields to start with x, y, z but got {fields}"
        #HACK to get ros2_numpy to cooperate with rosbags dtypes.
        #TODO write a script to do this for all types
        if type(msg) != PointCloud2:
            k = (PointCloud2, False)
            k2 = (type(msg), False)
            ros2_numpy.registry._to_numpy[k2] = ros2_numpy.registry._to_numpy[k]

        res = PointCloudTorch(device=device)
        pcl_np = ros2_numpy.numpify(msg)
        xyz = pcl_np['xyz']

        # Copy the array to ensure strides are compatible with PyTorch
        xyz = np.array(xyz, copy=True)
        res.pts = torch.tensor(xyz).float().to(res.device)

        if len(fields) > 3:
            res.features = torch.tensor(read_pointcloud2_fields(msg, fields[3:]), device=res.device)
            res.feature_keys = FeatureKeyList(label=list(fields[3:]), metainfo=['ros'] * len(fields[3:]))

        res.stamp = stamp_to_time(msg.header.stamp)
        res.frame_id = msg.header.frame_id
        return res

    def from_numpy(pts, features=None, feature_keys=None, device='cpu'):
        res = PointCloudTorch(device=device)
        res.pts = torch.tensor(pts, dtype=torch.float32, device=device)
        if features is not None:
            res.features = torch.tensor(features, dtype=torch.float32, device=device)
            res.feature_keys = feature_keys

        return res

    def from_torch(pts, features=None, feature_keys=None):
        res = PointCloudTorch(device=pts.device)
        res.pts = pts.float()
        if features is not None:
            assert features.shape == (len(pts), len(feature_keys)), \
                f"Expected features of shape [{len(pts)}, {len(feature_keys)}] but got {features.shape}"
            res.features = features.float()
            res.feature_keys = feature_keys
        return res

    def to_rosmsg(self):
        points = self.pts.cpu().numpy().astype(np.float32)
        features = self.features.cpu().numpy().astype(np.float32)
        is_rgb = all([k in self.feature_keys.label for k in RGB_KEYS.label])

        msg = PointCloud2()
        msg.height = 1
        msg.width = points.shape[0]
        msg.point_step = 12

        msg.fields = [PointField(name=n, offset=4*i, datatype=PointField.FLOAT32, count=msg.width) for i,n in enumerate('xyz')]

        data = points

        # r, g, b go out as the one packed rgb field rviz reads
        if is_rgb:
            colors = features[:, [self.feature_keys.index(k) for k in RGB_KEYS.label]]
            msg.point_step += 4
            msg.fields.append(PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=msg.width))

            r = (colors[:, 0] * 255).astype(np.uint32)
            g = (colors[:, 1] * 255).astype(np.uint32)
            b = (colors[:, 2] * 255).astype(np.uint32)
            rgb = (r<<16) | (g<<8) | (b<<0)
            rgb.dtype = np.float32

            data = np.concatenate([data, rgb.reshape(-1, 1)], axis=-1)

        for i, key in enumerate(self.feature_keys.label):
            if is_rgb and key in RGB_KEYS.label:
                continue
            msg.fields.append(PointField(name=key, offset=msg.point_step, datatype=PointField.FLOAT32, count=1))
            msg.point_step += 4
            data = np.concatenate([data, features[:, [i]]], axis=-1)

        data = data.flatten()

        # borrowing from https://github.com/Box-Robotics/ros2_numpy/blob/humble/ros2_numpy/point_cloud2.py
        mem_view = memoryview(data)

        if mem_view.nbytes > 0:
            array_bytes = mem_view.cast("B")
        else:
            array_bytes = b""

        as_array = array.array("B")
        as_array.frombytes(array_bytes)

        msg.data = as_array
            
        msg.header.stamp = time_to_stamp(self.stamp)
        msg.header.frame_id = self.frame_id
        return msg

    def to_kitti(self, base_dir, idx):
        """
        Save one frame as <idx>.npy, columns x, y, z then the features

        The topic's info.yaml names the columns under feature_keys. They are
        the same for every frame of a topic.
        """
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, 'frame_id', self.frame_id)

        save_fp = os.path.join(base_dir, "{:08d}.npy".format(idx))

        pts = self.pts
        if len(self.feature_keys) > 0:
            pts = torch.cat([pts, self.features], dim=-1)

        update_info_file(base_dir, 'feature_keys', (XYZ_KEYS + self.feature_keys).dump())
        np.save(save_fp, pts.cpu().numpy())

    def from_kitti(base_dir, idx, device='cpu'):
        """
        Read one frame of a KITTI pointcloud topic

        Columns are named by feature_keys in the topic's info.yaml. A topic
        saved without them is read by its column count, see UNNAMED_COLUMNS.

        Args:
            base_dir (str): topic dir e.g. <run>/sensors/velodyne_1
            idx (int): frame to read
        Returns:
            pc (PointCloudTorch): pts [N x 3], features [N x F]
        """
        stamp = read_frame_stamp(base_dir, idx)
        fp = os.path.join(base_dir, "{:08d}.npy".format(idx))

        pts = torch.tensor(np.load(fp), device=device).float()
        pc = PointCloudTorch(device=device)
        pc.pts = pts[:, :3]

        saved_keys = read_info_file(base_dir, 'feature_keys', default_value=None)
        column_keys = FeatureKeyList.load(saved_keys) if saved_keys else UNNAMED_COLUMNS[pts.shape[-1]]

        if len(column_keys) > 3:
            pc.features = pts[:, 3:]
            pc.feature_keys = column_keys[3:]

        pc.stamp = stamp
        pc.frame_id = read_info_file(base_dir,  'frame_id')

        return pc

    def rand_init(device='cpu'):
        pts = torch.rand(10000, 3, device=device)
        feats = torch.rand(10000, 5, device=device)
        fks = FeatureKeyList(
            label = [f"feat_{i}" for i in range(5)],
            metainfo = ["rand"] * 5
        )

        pct = PointCloudTorch.from_torch(pts, features=feats, feature_keys=fks)
        pct.frame_id = 'random'
        pct.stamp = np.random.rand()

        return pct

    def __eq__(self, other):
        if self.frame_id != other.frame_id:
            return False

        if abs(self.stamp - other.stamp) > 1e-8:
            return False

        if not torch.allclose(self.pts, other.pts):
            return False

        if self.feature_keys != other.feature_keys:
            return False

        if len(self.feature_keys) > 0 and not torch.allclose(self.features, other.features):
            return False

        return True

    def to(self, device):
        self.device = device
        self.pts = self.pts.to(device)
        self.features = self.features.to(device)
        return self
        
    def __repr__(self):
        return "PointCloudTorch of shape {} (feats: {}, time = {:.2f}, frame_id = {}, device = {})".format(self.pts.shape, self.feature_keys.label, self.stamp, self.frame_id, self.device)

class FeaturePointCloudTorch(TorchCoordinatorDataType):
    """
    PointCloud with an abritrary set of point features

    Major difference is that not all points need have a feature,
        so maintain an additional mask, such that pts[mask] = features
    """
    to_rosmsg_type = PointCloud2
    from_rosmsg_type = PointCloud2
    time_spec = TimeSpec.SYNC

    def __init__(self, feature_keys, device):
        super().__init__()
        self.pts = torch.zeros(0, 3, device=device)
        self.features = torch.zeros(0, 0, device=device)
        self.feat_mask = torch.zeros(0, device=device, dtype=torch.bool)
        self.feature_keys = feature_keys
        self.device = device

    def clone(self):
        out = FeaturePointCloudTorch(feature_keys=self.feature_keys, device=self.device)
        out.pts = self.pts.clone()
        out.features = self.features.clone()
        out.feat_mask = self.feat_mask.clone()
        out.stamp = self.stamp
        out.frame_id = self.frame_id
        return out

    def apply_mask(self, mask):
        """
        Same as PointCloudTorch.apply_mask, but feat_mask is masked too and
        the feature rows of dropped points go with them

        Args:
            mask: [N] bool tensor where N=num pts 
        Returns: 
            FeaturePointCloudTorch with masked points
        """
        mask_pts = self.pts[mask]
        mask_feat_mask = self.feat_mask[mask]
        mask_feats = self.features[mask[self.feat_mask]]

        return FeaturePointCloudTorch.from_torch(
            pts=mask_pts,
            features=mask_feats,
            mask=mask_feat_mask,
            feature_keys=self.feature_keys
        )

    @property
    def feature_pts(self):
        return self.pts[self.feat_mask]

    @property
    def non_feature_pts(self):
        return self.pts[~self.feat_mask]

    def from_rosmsg(msg, device):
        warnings.warn('havent implemented ros->featpc yet')
        res = FeaturePointCloudTorch(device=device)
        return res

    def from_torch(pts, features, mask, feature_keys):
        assert len(mask) == len(pts), "expected len(mask) == len(pts)"
        assert mask.sum() == len(features), "expected mask.sum() == len(features)"
        assert features.shape[-1] == len(feature_keys), "expected features.shape[-1] == len(feature_keys)"

        res = FeaturePointCloudTorch(feature_keys=feature_keys, device=pts.device)
        res.pts = pts.float()
        res.features = features.float()
        res.feat_mask = mask.bool()
        return res
    
    def from_numpy(pts, features, mask, feature_keys, device):
        assert len(mask) == len(pts), "expected len(mask) == len(pts)"
        assert mask.sum() == len(features), "expected mask.sum() == len(features)"
        assert features.shape[-1] == len(feature_keys), "expected features.shape[-1] == len(feature_keys)"

        res = FeaturePointCloudTorch(feature_keys=feature_keys, device=device)
        res.pts = torch.tensor(pts, dtype=torch.float32, device=device)
        res.features = torch.tensor(features, dtype=torch.float32, device=device)
        res.feat_mask = torch.tensor(mask, dtype=torch.bool, device=device)
        return res
    
    def to_rosmsg(self):
        warnings.warn('havent implemented featpc->ros message yet')
        pass

    def to_kitti(self, base_dir, idx, hdf5=False):
        """define how to convert this dtype to a kitti file
        """
        update_timestamp_file(base_dir, idx, self.stamp)
        update_info_file(base_dir, 'frame_id', self.frame_id)
        
        data_fp = os.path.join(base_dir, "{:08d}_data.npz".format(idx))
        metadata_fp = os.path.join(base_dir, "{:08d}_metadata.yaml".format(idx))

        metadata = {
            'feature_keys': [
                f"{label}, {meta}" for label, meta in zip(
                    self.feature_keys.label,
                    self.feature_keys.metainfo
                )
            ]
        }

        data = {
            'pts': self.pts.cpu().numpy(),
            'features': self.features.cpu().numpy(),
            'feat_mask': self.feat_mask.cpu().numpy()
        } 

        if hdf5:
            data_fp = os.path.join(base_dir, "{:08d}_data.hdf5".format(idx))
            with h5py.File(data_fp, 'w') as h5_fp:
                ## save data
                h5_fp.create_group('data')
                for k,v in data.items():
                    ## TODO explore gzip vs. lzf, etc.
                    h5_fp.create_dataset(f"data/{k}", data=v, compression='lzf')

                ## save feature keys
                h5_fp.create_group('feature_keys')
                h5_fp.create_dataset("feature_keys/label", data=self.feature_keys.label, dtype=h5py.string_dtype())
                h5_fp.create_dataset("feature_keys/metainfo", data=self.feature_keys.metainfo, dtype=h5py.string_dtype())

        else:
            data_fp = os.path.join(base_dir, "{:08d}_data.npz".format(idx))
            metadata_fp = os.path.join(base_dir, "{:08d}_metadata.yaml".format(idx))

            save_yaml(metadata, metadata_fp)
            np.savez(data_fp, **data)

    def from_kitti(base_dir, idx, device='cpu'):
        """define how to convert this dtype from a kitti file
        """
        stamp = read_frame_stamp(base_dir, idx)
        h5_fp = os.path.join(base_dir, "{:08d}_data.hdf5".format(idx))

        if os.path.exists(h5_fp):
            with h5py.File(h5_fp, "r") as h5_fp:
                labels = [x.decode() for x in h5_fp['feature_keys']['label']]
                metas = [x.decode() for x in h5_fp['feature_keys']['metainfo']]
                pc_data = {k:np.array(v) for k,v in h5_fp["data"].items()}

        else:
            metadata_fp = os.path.join(base_dir, "{:08d}_metadata.yaml".format(idx))
            metadata = yaml.safe_load(open(metadata_fp, 'r'))

            labels, metas = zip(*[s.split(', ') for s in metadata['feature_keys']])
        
            data_fp = os.path.join(base_dir, "{:08d}_data.npz".format(idx))
            pc_data = np.load(data_fp)

        pts = torch.tensor(pc_data['pts'], dtype=torch.float, device=device)
        features = torch.tensor(pc_data['features'], dtype=torch.float, device=device)
        mask = torch.tensor(pc_data['feat_mask'], dtype=torch.bool, device=device)

        feature_keys = FeatureKeyList(label=list(labels), metainfo=list(metas))

        fpct = FeaturePointCloudTorch.from_torch(pts=pts, features=features, mask=mask, feature_keys=feature_keys)

        fpct.stamp = stamp
        fpct.frame_id = read_info_file(base_dir,  'frame_id')

        return fpct

    def to(self, device):
        self.device=device
        self.pts = self.pts.to(device)
        self.feat_mask = self.feat_mask.to(device)
        self.features = self.features.to(device)
        return self
    
    def rand_init(device='cpu'):
        pts = torch.rand(10000, 3, device=device)
        feats = torch.randn(5000, 5, device=device)
        idxs = torch.randperm(10000)[:5000]
        mask = torch.zeros(10000, dtype=torch.bool, device=device)
        mask[idxs] = True

        fks = FeatureKeyList(
            label = [f"feat_{i}" for i in range(5)],
            metainfo = ["rand"] * 5
        )

        fpct = FeaturePointCloudTorch.from_torch(pts=pts, features=feats, mask=mask, feature_keys=fks)
        fpct.frame_id = 'random'
        fpct.stamp = np.random.rand()
        return fpct

    def __eq__(self, other):
        if self.frame_id != other.frame_id:
            return False

        if abs(self.stamp - other.stamp) > 1e-8:
            return False

        if not torch.allclose(self.pts, other.pts):
            return False

        if not torch.allclose(self.features, other.features):
            return False

        if not (self.feat_mask == other.feat_mask).all():
            return False

        return True

    def __repr__(self):
        return "FeaturePointCloudTorch of shape {} (feats: {}, feat_size: {}, time = {:.2f}, frame_id = {}, device = {})".format(self.pts.shape, self.feature_keys, self.features.shape, self.stamp, self.frame_id, self.device)
