#!/usr/bin/env python3
"""
Pack a KITTI dataset dir into HDF5 files, or unpack one. The layout is in
ros_torch_converter/h5_utils.py.

  pack_h5.py --src <kitti dir> --dst <h5 dir>
  pack_h5.py --src <h5 dir> --dst <kitti dir> --unpack
"""
import argparse

from ros_torch_converter.h5_utils import pack_run, unpack_run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', required=True, help='KITTI dataset dir, or packed dir with --unpack')
    parser.add_argument('--dst', required=True, help='dir to write, must not exist yet')
    parser.add_argument('--unpack', action='store_true', help='HDF5 back to a KITTI dataset dir')
    args = parser.parse_args()

    if args.unpack:
        unpack_run(args.src, args.dst)
    else:
        manifest = pack_run(args.src, args.dst)
        print(f"packed {len(manifest)} topics, {sum(e['src_bytes'] for e in manifest) / 1e9:.2f} GB")
