import numpy as np
import json
import argparse
import os

def convert_to_target_format(input_path, config_path, output_path):
    # 读取config.json
    with open(config_path, 'r') as f:
        config = json.load(f)
    test_cfg = config['test']
    start, end, skip = test_cfg['start'], test_cfg['end'], test_cfg['skip']
    indices = list(range(start, end, skip))
    n = len(indices)

    # 读取原始参数
    data = np.load(input_path)
    betas = data['betas']           # (10,)
    thetas = data['thetas']         # (617, 72)
    transl = data['transl']         # (617, 3)

    # 生成目标格式
    out_betas = np.tile(betas[None, :], (n, 1))                # (n, 10)
    out_global_orient = thetas[indices, :3]                    # (n, 3)
    out_body_pose = thetas[indices, 3:]                        # (n, 69)
    out_transl = transl[indices]                               # (n, 3)

    # 保存
    np.savez(output_path,
             betas=out_betas,
             global_orient=out_global_orient,
             body_pose=out_body_pose,
             transl=out_transl)
    print(f"Saved to {output_path}")
    print(f"betas: {out_betas.shape}, global_orient: {out_global_orient.shape}, body_pose: {out_body_pose.shape}, transl: {out_transl.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='原始SMPL参数npz文件')
    parser.add_argument('--config', required=True, help='config.json路径')
    parser.add_argument('--output', required=True, help='输出npz路径')
    args = parser.parse_args()
    convert_to_target_format(args.input, args.config, args.output)

