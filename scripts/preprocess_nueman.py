import os
import pickle
from pathlib import Path
import numpy as np
import cv2
import tqdm
import torch
import json
import os.path as osp
import shutil
import yaml
def load_pkl(fpath):
    with open(fpath, "rb") as f:
        return pickle.load(f, encoding="latin")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default='/home/yuanhai/myprogram/ml-hugs/data/neuman/dataset',
                        help="path to the PeopleSnapshotData")
    parser.add_argument("--subject", type=str, default="seattle", help="sequence to process")
    parser.add_argument("--outdir", type=str, default='data/nueman', help="path to output")

    args = parser.parse_args()

    dirpath = os.path.join(args.root, args.subject,'4d_humans')
    if args.outdir is None:
        outdir = Path(f"/home/yuanhai/myprogram/EdgeAvatar/data/nueman/{args.subject}")
    else:
        outdir = Path(args.outdir) / args.subject
    os.makedirs(outdir, exist_ok=True)

    images_path = os.path.join(outdir, "images")
    masks_path = os.path.join(outdir, "masks")
    os.makedirs(images_path, exist_ok=True)
    os.makedirs(masks_path, exist_ok=True)


    original_image_path = osp.join(dirpath, "images")
    root_images = [osp.join(original_image_path, f) for f in os.listdir(original_image_path) if
                  os.path.isfile(os.path.join(original_image_path, f))]
    root_images.sort()



    for image in tqdm.tqdm(root_images):
        file_name = int(image.split("/")[-1].split(".")[0].split('_')[1])
        mask = image.replace("images", "masks").replace('image','mask')
        shutil.copy(image, osp.join(outdir, 'images',f'image_{file_name:04d}.png'))
        shutil.copy(mask, osp.join(outdir, 'masks',f'mask_{file_name:04d}.png'))



    smpl_path = osp.join(dirpath, "smpl_optimized_aligned_scale.npz")
    smpl_info = dict(np.load(smpl_path,allow_pickle=True))
    data_length = len(smpl_info['body_pose'])
    all_theta = np.zeros(shape=(data_length,72), dtype=np.float32)
    all_transl = np.zeros(shape=(data_length,3), dtype=np.float32)
    all_scale = np.zeros(shape=(data_length,1), dtype=np.float32)
    all_betas = smpl_info['betas'][0]*0
    for index in range(data_length):
        global_orient = smpl_info['global_orient'][index]
        body_pose = smpl_info['body_pose'][index]
        betas = smpl_info['betas'][index]
        transl = smpl_info['transl'][index]

        all_betas+=betas
        all_theta[index] = np.concatenate((global_orient, body_pose), axis=0)
        all_transl[index] = transl

        scale = smpl_info['scale'][index]
        all_scale[index] =scale

    all_betas /= float(data_length)


    smpl_params = {
        "betas": all_betas.astype(np.float32),
        "thetas":all_theta.astype(np.float32),
        "transl": all_transl.astype(np.float32),
        "scale": all_scale.astype(np.float32),
    }
    np.savez(str(outdir / "poses.npz"), **smpl_params)



    camera_path = osp.join(dirpath, "cameras.npz")
    out_camera = osp.join(outdir, "cameras.npz")
    shutil.copy(camera_path, out_camera)

