import os
import numpy as np
import cv2
import yaml
import json
from model.smplx_utils import smplx_utils
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def process_zju_mocap(smpl_folder, out_path):
    npy_files = sorted([f for f in os.listdir(smpl_folder) if f.endswith('.npz')],
                       key=lambda x: int(os.path.splitext(x)[0]))
    thetas = []
    transl = []
    betas =  []

    for idx, fname in enumerate(npy_files):
        data = dict(np.load(os.path.join(smpl_folder, fname)))
        pose = np.zeros(72)  # (72,)
        pose[:3] = data['root_orient'].reshape(-1)  # (3,)
        pose[3:66] = data['pose_body'].reshape(-1)  # (63,)
        pose[66:72] = data['pose_hand'].reshape(-1)  # (6,)

        shapes = data['betas'].reshape(-1)  # (10,)
        trans = data['trans']

        # 保存优化后的参数
        thetas.append(pose)
        transl.append(trans)
        betas.append(shapes)

    thetas = np.stack(thetas, axis=0)   # (N,72)
    transl = np.stack(transl, axis=0)   # (N,3)
    # 求一个平均的beta
    betas = np.mean(np.stack(betas, axis=0), axis=0)  # (10,)


    np.savez(out_path, betas=betas, thetas=thetas, transl=transl)
    print(f"Saved to {out_path}")

def convert_images_and_masks(src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir):
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)
    img_files = sorted([f for f in os.listdir(src_img_dir) if f.endswith('.jpg')])
    mask_files = sorted([f for f in os.listdir(src_mask_dir) if f.endswith('.png')])
    assert len(img_files) == len(mask_files), "图片和mask数量不一致"

    for idx, (img_name, mask_name) in enumerate(zip(img_files, mask_files)):
        # 处理图片
        img = cv2.imread(os.path.join(src_img_dir, img_name))
        img_out_name = f"image_{idx:04d}.png"
        cv2.imwrite(os.path.join(dst_img_dir, img_out_name), img)

        # 处理mask
        mask = cv2.imread(os.path.join(src_mask_dir, mask_name))
        # 转为灰度并二值化
        mask_bin = (mask.sum(axis=2) > 0).astype(np.uint8)  # 非零为1
        alpha = mask_bin * 255

        #----------mask缩减边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        # alpha = cv2.erode(alpha, kernel)
        # alpha = cv2.blur(alpha, (3, 3))
        #----------mask缩减边缘


        # 再次二值化，保证输出为0或255
        alpha = (alpha > 127).astype(np.uint8) * 255
        mask_out_name = f"mask_{idx:04d}.png"
        cv2.imwrite(os.path.join(dst_mask_dir, mask_out_name), alpha)

def convert_camera_single(cam_params_json, out_npz, camera_name, height=1080, width=1080):
    with open(cam_params_json, 'r') as f:
        cam_data = json.load(f)

    # 确保camera_name为字符串格式
    cam_name = str(camera_name)
    
    if cam_name not in cam_data:
        raise ValueError(f"Camera {cam_name} not found in camera parameters")

    cam_info = cam_data[cam_name]
    
    # 提取相机参数
    cam_Ks = np.array(cam_info['K']).astype('float32')
    cam_Rs = np.array(cam_info['R']).astype('float32') 
    cam_Ts = np.array(cam_info['T']).astype('float32')
    cam_Ds = np.array(cam_info['D']).flatten().astype('float32')

    K = cam_Ks  # (3, 3)
    D = cam_Ds  # (5,)

    # 使用OpenCV去畸变，得到新的K
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (width, height), 0)
    # new_K为(3,3)，直接保存

    # cam_Rs精度低，重新奇异值分解计算R
    _R = cam_Rs
    u, s, vh = np.linalg.svd(_R)
    new_R = u @ vh
    cam_Rs = new_R

    E = np.eye(4)  # (4, 4)
    cam_T = cam_Ts.flatten()
    E[:3, :3] = cam_Rs
    E[:3, 3] = cam_T

    np.savez(
        out_npz,
        intrinsic=new_K,
        extrinsic=E,
        height=np.array([height]),
        width=np.array([width])
    )
    print(f"Saved undistorted camera {camera_name} to {out_npz}")

if __name__ == '__main__':
    name_num = '377'
    camera_name = "6"  # 使用字符串格式的相机名



    smpl_folder = r'/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/processed/aft_precessed/CoreView_'+name_num+'/models'  # 修改为你的SMPL文件夹路径
    out_path = r'/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/'+name_num+'/poses.npz'  # 输出文件路径
    process_zju_mocap(smpl_folder, out_path)

    # 示例用法（请根据实际路径修改）
    src_img_dir = '/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/CoreView_'+name_num+'/Camera_B'+camera_name
    src_mask_dir = '/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/CoreView_'+name_num+'/mask_cihp/Camera_B'+camera_name
    dst_img_dir = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/'+name_num+'/images'
    dst_mask_dir = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/'+name_num+'/masks'
    convert_images_and_masks(src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir)

    # 相机参数转换示例（只导出一个相机，需指定相机名）
    cam_params_json = '/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/processed/aft_precessed/CoreView_'+name_num+'/cam_params.json'  # 修改为实际的JSON文件路径
    out_npz = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/'+name_num+'/cameras.npz'
    convert_camera_single(cam_params_json, out_npz, camera_name, height=1024, width=1024)
