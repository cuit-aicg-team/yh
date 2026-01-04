import os
import shutil
import numpy as np
import torch

# 模式选择： "default" 或 "pre_split"
mode = "pre_split"  # "pre_split"表示已分割好SMPL参数，只分割图片和mask

# 配置划分规则
#377
# split_config = {
#     "gender": "female",
#     "train": {"start": 0, "end": 525, "skip": 4},
#     "test": {"start": 2, "end": 616, "skip": 4},
# }


#387
# split_config = {
#     "gender": "female",
#     "train": {"start": 0, "end": 649, "skip": 4},
#     "test": {"start": 2, "end": 649, "skip": 4},
# }

#393_crop
# split_config = {
#     "gender": "female",
#     "train": {"start": 0, "end": 550, "skip": 4},
#     "test": {"start": 2, "end": 625, "skip": 4},
# }

#394_crop
split_config = {
    "gender": "female",
    "train": {"start": 0, "end": 400, "skip": 4},
    "test": {"start": 404, "end": 599, "skip": 4},
}

# 输入和输出路径
input_path = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/394_crop'
save_base_path = '/home/yuanhai/myprogram/GaussianAvatar/data/data_checkpoints_4peoplesnapshot/data_checkpoints_4peoplesnapshot/data/394_crop'

# 定义文件夹路径
input_images_path = os.path.join(input_path, "images")
input_masks_path = os.path.join(input_path, "masks")

# 加载相机参数
our_camera = dict(np.load(os.path.join(input_path, 'cameras.npz')))
camera_params = {
    "extrinsic": our_camera["extrinsic"],
    "intrinsic": our_camera["intrinsic"],
}

# 创建保存文件夹
for model in ["train", "test"]:
    os.makedirs(os.path.join(save_base_path, model, "images"), exist_ok=True)
    os.makedirs(os.path.join(save_base_path, model, "masks"), exist_ok=True)

if mode == "default":
    # 默认模式，读取poses.npz
    our_smpl_params = dict(np.load(os.path.join(input_path, 'poses.npz')))
    smpl_params = {
        "beta": our_smpl_params["betas"][np.newaxis, :],  # beta 通常不变化
        "body_pose": our_smpl_params["thetas"],
        "trans": our_smpl_params["transl"],
    }

    # 处理数据
    for model, config in split_config.items():
        if model not in ["train", "test"]:
            continue

        indices = list(range(config["start"], config["end"], config["skip"]))

        # 分割 SMPL 参数
        smpl_params_split = {
            "beta": torch.tensor(smpl_params["beta"], dtype=torch.float32),
            "body_pose": torch.tensor(smpl_params["body_pose"][indices], dtype=torch.float32),
            "trans": torch.tensor(smpl_params["trans"][indices], dtype=torch.float32),
        }

        # 保存相机参数和 SMPL 参数
        save_path = os.path.join(save_base_path, model)
        np.savez(os.path.join(save_path, "cam_parms.npz"), **camera_params)
        torch.save(smpl_params_split, os.path.join(save_path, "smpl_parms.pth"))

        # 处理图像和掩码文件
        for idx, src_idx in enumerate(indices):
            src_image_path = os.path.join(input_images_path, f"image_{src_idx:04d}.png")
            src_mask_path = os.path.join(input_masks_path, f"mask_{src_idx:04d}.png")

            dest_image_path = os.path.join(save_path, "images", f"{idx:08d}.png")
            dest_mask_path = os.path.join(save_path, "masks", f"{idx:08d}.png")

            if os.path.exists(src_image_path):
                shutil.copy(src_image_path, dest_image_path)
            else:
                print(f"[警告] 未找到源图像文件: {src_image_path}")

            if os.path.exists(src_mask_path):
                shutil.copy(src_mask_path, dest_mask_path)
            else:
                print(f"[警告] 未找到源掩码文件: {src_mask_path}")

        print(f"[完成] {model} 数据保存到: {save_path}")

elif mode == "pre_split":
    # 已分割SMPL参数模式，只分割图片和mask
    for model, config in split_config.items():
        if model not in ["train", "test"]:
            continue

        # 直接读取anim_nerf_{model}.npz
        smpl_npz_path = os.path.join(input_path, "poses", f"anim_nerf_{model}.npz")
        if not os.path.exists(smpl_npz_path):
            print(f"[警告] 未找到SMPL参数文件: {smpl_npz_path}")
            continue

        smpl_data = dict(np.load(smpl_npz_path))

        # beta处理：计算平均值并保持(1,10)形状
        if smpl_data["betas"].shape[0] > 1:
            # 如果是(N,10)，计算平均值得到(1,10)
            beta_avg = np.mean(smpl_data["betas"], axis=0, keepdims=True)
        else:
            # 如果已经是(1,10)，直接使用
            beta_avg = smpl_data["betas"]

        # 将global_orient拼接到body_pose前面
        combined_body_pose = np.concatenate([smpl_data["global_orient"], smpl_data["body_pose"]], axis=1)

        # 格式转换为tensor
        smpl_params_split = {
            "beta": torch.tensor(beta_avg, dtype=torch.float32),
            "body_pose": torch.tensor(combined_body_pose, dtype=torch.float32),
            "trans": torch.tensor(smpl_data["transl"], dtype=torch.float32),
        }

        save_path = os.path.join(save_base_path, model)
        np.savez(os.path.join(save_path, "cam_parms.npz"), **camera_params)
        torch.save(smpl_params_split, os.path.join(save_path, "smpl_parms.pth"))

        # 分割图片和mask
        indices = list(range(config["start"], config["end"], config["skip"]))
        for idx, src_idx in enumerate(indices):
            src_image_path = os.path.join(input_images_path, f"image_{src_idx:04d}.png")
            src_mask_path = os.path.join(input_masks_path, f"mask_{src_idx:04d}.png")

            dest_image_path = os.path.join(save_path, "images", f"{idx:08d}.png")
            dest_mask_path = os.path.join(save_path, "masks", f"{idx:08d}.png")

            if os.path.exists(src_image_path):
                shutil.copy(src_image_path, dest_image_path)
            else:
                print(f"[警告] 未找到源图像文件: {src_image_path}")

            if os.path.exists(src_mask_path):
                shutil.copy(src_mask_path, dest_mask_path)
            else:
                print(f"[警告] 未找到源掩码文件: {src_mask_path}")

        print(f"[完成] {model} 数据保存到: {save_path}")

print("[全部完成] 数据处理完成！")
