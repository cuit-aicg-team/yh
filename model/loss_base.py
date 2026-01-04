# The base class for GaussianSplatting Loss.
# Contributer(s): Neil Z. Shao
# All rights reserved. Prometheus 2022-2024.
import os
import cv2
import numpy as np
import json
import torch
import torch.nn.functional as thf

from model.smplx_utils.smplx import SMPLH
from utils.loss_utils import l1_loss, ssim, LPIPS
from utils.image_utils import psnr
from utils.metrics import img_mse, img_ssim, img_psnr, perceptual
from dataset.dataset_helper import make_dataloader
from gaussian_renderer import network_gui
from tqdm import tqdm
from scene.dataset_readers import make_scene_camera
from model import libcore


def differentiable_face_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    PyTorch可微分面法线计算（支持GPU和自动求导）

    参数：
    vertices: (n,3) float tensor，顶点坐标（需requires_grad）
    faces:    (m,3) long tensor，三角形顶点索引

    返回：
    normals: (m,3) float tensor，单位法向量（保留梯度）
    """
    # 确保输入为正确类型（重要！）
    assert faces.dtype == torch.long, "Faces must be long tensor"

    # 提取所有三角形顶点 (m,3,3)
    tris = vertices[faces]  # 自动保留梯度

    # 计算边向量 (m,3)
    edge_A = tris[:, 1] - tris[:, 0]  # v1 - v0
    edge_B = tris[:, 2] - tris[:, 0]  # v2 - v0

    # 批量叉乘 (保持梯度)
    normals = torch.cross(edge_A, edge_B, dim=-1)  # 必须指定dim=-1

    # 安全归一化（防止零除法）
    lengths = torch.norm(normals, p=2, dim=1, keepdim=True)  # L2范数
    lengths = lengths.clamp_min(1e-6)  # 最小长度阈值
    normals = normals / lengths  # 自动广播

    return normals  # 与vertices共享计算图

def record_metrics(path, iteration, psnr, ssim, lpips, n_gauss):
    flag =False
    # 构造记录文件的路径
    record_file = os.path.join(path, 'record.txt')
    name = os.path.dirname(record_file)
    # 确保目录存在
    os.makedirs(name, exist_ok=True)

    # 构造当前迭代的数据格式
    iteration_data = f"{iteration}:PSNR: {psnr:.8f} SSIM: {ssim:.8f} LPIPS: {lpips:.8f} n_gauss: {n_gauss}\n"

    # 读取文件的第一行（最大PSNR记录）
    max_psnr = None
    max_psnr_data = None
    if os.path.exists(record_file):
        with open(record_file, "r") as file:
            first_line = file.readline().strip()
            if first_line.startswith("Max PSNR"):
                # 提取第一行中PSNR和其他数据
                max_psnr_info = first_line.split(" ")
                max_psnr = float(max_psnr_info[4])
                max_psnr_data = first_line + "\n"
    else:
        # 如果文件不存在，则创建并写入初始数据
        max_psnr = psnr  # 当前PSNR即为最大PSNR
        max_psnr_data = f"Max PSNR: {iteration}: PSNR: {max_psnr:.8f} SSIM: {ssim:.8f} LPIPS: {lpips:.8f} n_gauss: {n_gauss}\n"
        with open(record_file, "w") as file:
            file.write(max_psnr_data)

    # 如果当前PSNR大于已记录的最大PSNR，更新第一行数据
    if max_psnr is None or psnr > max_psnr:
        flag =True
        max_psnr_data = f"Max PSNR: {iteration}: PSNR: {psnr:.8f} SSIM: {ssim:.8f} LPIPS: {lpips:.8f} n_gauss: {n_gauss}\n"
        # 将最大PSNR写在第一行，保持其他数据
        with open(record_file, "r") as file:
            other_lines = file.readlines()[1:]
        with open(record_file, "w") as file:
            file.write(max_psnr_data)
            file.writelines(other_lines)
    else:
        # 保留最大PSNR数据，追加当前迭代的数据
        with open(record_file, "a") as file:
            file.write(iteration_data)

    # 将当前迭代数据追加写入文件
    with open(record_file, "a") as file:
        file.write(iteration_data)
    return flag





class LossBase(torch.nn.Module):
    def __init__(self, gs_model, optimizer_config) -> None:
        super().__init__()
        self.gs_model = gs_model
        self.optimizer_config = optimizer_config
        self.lpips = LPIPS(eval=False).cuda()

    def collect_loss(self, gt_image, image, gt_alpha_mask=None,iteration=None):
        Ll1 = l1_loss(image, gt_image)

        if self.optimizer_config.get('lambda_ssim', 0) > 0:
            Lssim = 1.0 - ssim(image, gt_image)
            loss = (1.0 - self.optimizer_config.lambda_ssim) * Ll1 + self.optimizer_config.lambda_ssim * Lssim
        else:
            loss = Ll1

        if self.optimizer_config.get('lambda_rgb_mse', 0) > 0:
            Ll2 = thf.mse_loss(image, gt_image)
            loss += self.optimizer_config.lambda_rgb_mse * Ll2

        if self.optimizer_config.get('lambda_perceptual', 0) > 0:
            if gt_alpha_mask is not None:
                Llpips = self.lpips(gt_image * gt_alpha_mask, image * gt_alpha_mask).squeeze()
            else:
                Llpips = self.lpips(gt_image, image).squeeze()
            loss += self.optimizer_config.lambda_perceptual * Llpips

        if self.optimizer_config.get('lambda_sparsity', 0) > 0:
            loss += self.optimizer_config.lambda_sparsity * self.gs_model.get_opacity.mean()

        if self.optimizer_config.get('lambda_scaling', 0) > 0:
            thresh_scaling_max = self.optimizer_config.get('thresh_scaling_max', 0.008)
            thresh_scaling_ratio = self.optimizer_config.get('thresh_scaling_ratio', 10.0)
            max_vals = self.gs_model.get_scaling.max(dim=-1).values
            min_vals = self.gs_model.get_scaling.min(dim=-1).values
            ratio = max_vals / min_vals
            thresh_idxs = (max_vals > thresh_scaling_max) & (ratio > thresh_scaling_ratio)
            if thresh_idxs.sum() > 0:
                loss += self.optimizer_config.lambda_scaling * max_vals[thresh_idxs].mean()


            if self.optimizer_config.get('lambda_all_scaling',0) > 0:
                sc_idx=max_vals > self.optimizer_config.get('all_max_scaling',100.0)
                if sc_idx.sum() > 0:
                    loss += self.optimizer_config.get('lambda_all_scaling') * max_vals[sc_idx].mean()



        ###SMPL法线约束
        our_normal = differentiable_face_normals(self.gs_model.SMPL_offxyz, self.gs_model.cano_faces)
        smpl_normal = differentiable_face_normals(self.gs_model.mesh_verts, self.gs_model.cano_faces)


        ### SMPL法线约束（法线一致性损失）
        if self.optimizer_config.get('lambda_normal', 0) > 0 and iteration<5000:
            # 计算面法线间的余弦相似度（方向一致性）
            cos_sim = (our_normal * smpl_normal).sum(dim=1)  # 点积求和
            Lnormal = 1.0 - cos_sim.mean()  # 将相似度转换为损失项

            # 可选：添加角度约束（增强方向一致性）
            if self.optimizer_config.get('lambda_angle', 0) > 0:
                angles = torch.acos(cos_sim.clamp(-1 + 1e-6, 1 - 1e-6))  # 安全反余弦
                Langle = angles.mean() * 180 / np.pi  # 转换为角度制
                loss += self.optimizer_config.lambda_angle * Langle

            loss += self.optimizer_config.lambda_normal * Lnormal



        # if iteration<5000:
        #     offset=self.gs_model.get_xyz_offset
        #     diff = torch.abs(offset) - 0.003
        #     if diff>0:
        #         loss += diff*1000

        psnr_full = psnr(image, gt_image).mean().float().item()

        return {
            'loss': loss,
            'psnr_full': psnr_full,
        }

########## testing routine ##########
def visualize_compare(gt_image, image, psnr, ssim, lpips):
    compare = torch.concat([gt_image, image], dim=2)
    compare = (compare.permute([1, 2, 0]) * 255)[:, :, [2, 1, 0]].detach().cpu().numpy()
    compare = cv2.putText(compare, f'psnr/ssim/lpips', (20, compare.shape[0] - 50), 0, 1, (0, 0, 255))
    compare = cv2.putText(compare, f'{psnr:.4f}/{ssim:.4f}/{lpips:.4f}', 
                            (20, compare.shape[0] - 10), 0, 1, (0, 0, 255))
    
    err = (image - gt_image).abs().max(dim=0)[0].clip(0, 1)     
    from model import libcore       
    err_map = libcore.colorizeWeightsMap(err.detach().cpu().numpy(), min_val=0, max_val=1)
    compare = np.concatenate([compare, err_map], axis=1)
    return compare

# tensor to image
def write_tensor_image(fn, tensor, rgb2bgr=False):
    if len(tensor.shape) == 3:
        if tensor.shape[0] == 3 or tensor.shape[0] == 4:
            tensor = tensor.permute([1, 2, 0])

    if rgb2bgr:
        if tensor.shape[2] == 3:
            tensor = tensor[:, :, [2, 1, 0]]
        else:
            tensor = tensor[:, :, [2, 1, 0, 3]]
    
    cv2.imwrite(fn, (tensor.clamp(0, 1) * 255).detach().cpu().numpy().astype(np.uint8))

# testing routine
def testing_routine(pipe, frameset, gs_model, render_dir=None, compare_dir=None, verify=None):
    if render_dir is not None:
        os.makedirs(render_dir, exist_ok=True)
    if compare_dir is not None:
        os.makedirs(compare_dir, exist_ok=True)

    psnr_full = 0
    ssim_full = 0
    lpips_full = 0
    count = 0

    dataloader = make_dataloader(frameset, shuffle=False)
    data_iterator = iter(dataloader)

    with torch.no_grad():
        num_frames = len(frameset)
        pbar = tqdm(range(num_frames))
        for idx in pbar:
            batch = next(data_iterator)[0]
            frm_idx = batch['frm_idx']
            scene_cameras = batch['scene_cameras']

            # update to current posed mesh
            gs_model.update_to_posed_mesh(batch['mesh_info'])
                
            # there should be only one camera
            viewpoint_cam = scene_cameras[0].cuda()

            # render

            render_pkg = gs_model.render_to_camera(viewpoint_cam, pipe, background='white',is_test=False)
            image = render_pkg['render']
            gt_image = render_pkg['gt_image']

            _rmse = img_mse(image[None, ...], gt_image[None, ...], mask=None, error_type='rmse', use_mask=False)
            _ssim = img_ssim(image[None, ...], gt_image[None, ...])
            _psnr = img_psnr(image[None, ...], gt_image[None, ...], rmse=_rmse)
            _lpips = perceptual(image[None, ...], gt_image[None, ...], mask=None, use_mask=False)

            #############
            if verify is not None:
                network_gui.send_image_to_network(image, verify)
        
            #############
            if render_dir is not None:
                write_tensor_image(os.path.join(render_dir, f'{frm_idx:05d}.png'), image, rgb2bgr=True)
            if compare_dir is not None:
                compare = visualize_compare(gt_image, image, _psnr.item(), _ssim.item(), _lpips.item())
                cv2.imwrite(os.path.join(compare_dir, f'{frm_idx:05d}.jpg'), compare)
            
                # err_map = cv2.putText(err_map, f'psnr/ssim/lpips', (20, err_map.shape[0] - 50), 0, 1, (255, 255, 255))
                # err_map = cv2.putText(err_map, f'{_psnr.item():.4f}/{_ssim.item():.4f}/{_lpips.item():.4f}', 
                #                       (20, err_map.shape[0] - 10), 0, 1, (255, 255, 255))
                # cv2.imwrite(os.path.join(err_dir, f'{frm_idx:05d}.jpg'), err_map)
            #############

            psnr_full += _psnr.item()
            ssim_full += _ssim.item()
            lpips_full += _lpips.item()
            count += 1

            pbar.set_postfix({
                'psnr': f'{(psnr_full / count):.4f}({_psnr.item():.4f})',
                'ssim': f'{(ssim_full / count):.4f}({_ssim.item():.4f})',
                'lpips': f'{(lpips_full / count):.4f}({_lpips.item():.4f})',
            })

    print('psnr:', f'{(psnr_full / count):.4f}')
    print('ssim:', f'{(ssim_full / count):.4f}')
    print('lpips', f'{(lpips_full / count):.4f}')
    return {
        'psnr': psnr_full / count,
        'ssim': ssim_full / count,
        'lpips': lpips_full / count,
        'n_gauss': gs_model._xyz.shape[0],
    }


def testing_routine_our(pipe, frameset, gs_model, render_dir=None, compare_dir=None, verify=None, crop_box_file='crop_box.json'):
    import matplotlib.pyplot as plt
    import json

    if render_dir is not None:
        os.makedirs(render_dir, exist_ok=True)
    if compare_dir is not None:
        os.makedirs(compare_dir, exist_ok=True)

    psnr_full = 0
    ssim_full = 0
    lpips_full = 0
    count = 0

    dataloader = make_dataloader(frameset, shuffle=False)
    data_iterator = iter(dataloader)

    # 读取所有已保存的裁剪框，确保为dict类型
    crop_boxes = {}
    if os.path.exists(crop_box_file):
        with open(crop_box_file, 'r') as f:
            crop_boxes = json.load(f)
        # 如果是list，转为dict
        if isinstance(crop_boxes, list):
            crop_boxes = {str(i): box for i, box in enumerate(crop_boxes)}

    with torch.no_grad():
        num_frames = len(frameset)
        pbar = tqdm(range(num_frames))
        for idx in pbar:
            batch = next(data_iterator)[0]
            frm_idx = batch['frm_idx']
            scene_cameras = batch['scene_cameras']

            gs_model.update_to_posed_mesh(batch['mesh_info'])
            viewpoint_cam = scene_cameras[0].cuda()
            render_pkg = gs_model.render_to_camera(viewpoint_cam, pipe, background='white', is_test=False)
            image = render_pkg['render']
            gt_image = render_pkg['gt_image']

            # 转换为(H, W, C)并转为numpy，范围[0,1]
            image_np = image.permute(1, 2, 0).detach().cpu().numpy()
            gt_image_np = gt_image.permute(1, 2, 0).detach().cpu().numpy()

            # 每一帧都弹出绘制框或读取已保存的
            frm_key = str(int(frm_idx))
            if frm_key in crop_boxes:
                x1, y1, x2, y2 = crop_boxes[frm_key]
            else:
                from matplotlib.widgets import RectangleSelector

                crop_coords = {}
                confirmed = {'flag': False}

                def line_select_callback(eclick, erelease):
                    x1, y1 = int(eclick.xdata), int(eclick.ydata)
                    x2, y2 = int(erelease.xdata), int(erelease.ydata)
                    crop_coords['box'] = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

                def on_key(event):
                    if event.key == 'c':
                        if 'box' in crop_coords:
                            confirmed['flag'] = True
                            plt.close()
                    elif event.key == 'r':
                        crop_coords.clear()
                        ax.clear()
                        ax.imshow(np.clip(image_np[..., :3], 0, 1))
                        plt.draw()

                fig, ax = plt.subplots(1)
                ax.imshow(np.clip(image_np[..., :3], 0, 1))
                toggle_selector = RectangleSelector(
                    ax, line_select_callback,
                    useblit=True,
                    button=[1], minspanx=5, minspany=5, spancoords='pixels',
                    interactive=True
                )
                plt.title(f"请用鼠标画框，按c确认，按r重绘\nFrame: {frm_key}")
                fig.canvas.mpl_connect('key_press_event', on_key)
                while not confirmed['flag']:
                    plt.show()
                if 'box' not in crop_coords:
                    raise RuntimeError("未绘制裁剪框，无法继续。")
                x1, y1, x2, y2 = crop_coords['box']
                crop_boxes[frm_key] = [x1, y1, x2, y2]
                # 实时保存，防止中断丢失
                with open(crop_box_file, 'w') as f:
                    json.dump(crop_boxes, f)

            # 裁剪
            image_crop = image_np[y1:y2, x1:x2, :]
            gt_image_crop = gt_image_np[y1:y2, x1:x2, :]

            # 转为torch (C, H, W)
            image_crop_t = torch.from_numpy(image_crop).permute(2, 0, 1).to(image.device).float()
            gt_image_crop_t = torch.from_numpy(gt_image_crop).permute(2, 0, 1).to(gt_image.device).float()

            # 保证范围[0,1]
            image_crop_t = image_crop_t.clamp(0, 1)
            gt_image_crop_t = gt_image_crop_t.clamp(0, 1)

            # 计算指标
            _rmse = img_mse(image_crop_t[None, ...], gt_image_crop_t[None, ...], mask=None, error_type='rmse', use_mask=False)
            _ssim = img_ssim(image_crop_t[None, ...], gt_image_crop_t[None, ...])
            _psnr = img_psnr(image_crop_t[None, ...], gt_image_crop_t[None, ...], rmse=_rmse)
            _lpips = perceptual(image_crop_t[None, ...], gt_image_crop_t[None, ...], mask=None, use_mask=False)

            if verify is not None:
                network_gui.send_image_to_network(image, verify)

            if render_dir is not None:
                write_tensor_image(os.path.join(render_dir, f'{frm_idx:05d}.png'), image, rgb2bgr=True)
            if compare_dir is not None:
                compare = visualize_compare(
                    torch.from_numpy(gt_image_crop).permute(2, 0, 1),
                    torch.from_numpy(image_crop).permute(2, 0, 1),
                    _psnr.item(), _ssim.item(), _lpips.item()
                )
                cv2.imwrite(os.path.join(compare_dir, f'{frm_idx:05d}.jpg'), compare)

            psnr_full += _psnr.item()
            ssim_full += _ssim.item()
            lpips_full += _lpips.item()
            count += 1

            pbar.set_postfix({
                'psnr': f'{(psnr_full / count):.4f}({_psnr.item():.4f})',
                'ssim': f'{(ssim_full / count):.4f}({_ssim.item():.4f})',
                'lpips': f'{(lpips_full / count):.4f}({_lpips.item():.4f})',
            })

        print('psnr:',f'{(psnr_full / count):.4f}({_psnr.item():.4f})')
        print('ssim:', f'{(ssim_full / count):.4f}({_ssim.item():.4f})')
        print('lpips:',f'{(lpips_full / count):.4f}({_lpips.item():.4f})')
    # 运行结束后保存所有裁剪框
    with open(crop_box_file, 'w') as f:
        json.dump(crop_boxes, f)

    return {
        'psnr': psnr_full / count,
        'ssim': ssim_full / count,
        'lpips': lpips_full / count,
        'n_gauss': gs_model._xyz.shape[0],
    }




def run_testing(pipe, frameset_test, gs_model, model_path=None, iteration=None, verify=None,record_file=None):
    if model_path is not None:
        if iteration is not None:
            render_dir = os.path.join(model_path, f'evaluate/eval_{iteration}/render')
            compare_dir = os.path.join(model_path, f'evaluate/eval_{iteration}/compare')
            stats_fn = os.path.join(model_path, f'evaluate/eval_{iteration}/stats.json')
            animate_dir = os.path.join(model_path, f'anim/eval_{iteration}')
            record_file = os.path.join(model_path, f'evaluate')
            os.makedirs(animate_dir, exist_ok=True)
        else:
            render_dir = os.path.join(model_path, f'evaluate/eval/render')
            compare_dir = os.path.join(model_path, f'evaluate/eval/compare')
            stats_fn = os.path.join(model_path, f'evaluate/eval/stats.json')
            animate_dir = os.path.join(model_path, f'anim/eval_{iteration}')
            record_file = os.path.join(model_path, f'evaluate')
            os.makedirs(animate_dir, exist_ok=True)
    else:
        stats_fn = None

    stats = testing_routine(pipe, frameset_test, gs_model,
                                render_dir=render_dir,
                                compare_dir=compare_dir,
                                verify=verify)

    # stats = testing_routine_our(pipe, frameset_test, gs_model,
    #                         render_dir=render_dir,
    #                         compare_dir=compare_dir,
    #                         verify=verify,
    #                         crop_box_file = '/home/yuanhai/myprogram/EdgeAvatar/data/peoplesnapshot/male-4-casual/output-splatting/add_off_net_5000_add_normal2_allscale/point_cloud/iteration_40000/crop_box.json')
    # crop_box_file = os.path.join(model_path, 'crop_box.json')


    animate(pipe,gs_model,frameset_test,animate_dir)

    flag = record_metrics(path=record_file, iteration=iteration, psnr=stats['psnr'], ssim=stats['ssim'],
                          lpips=stats['lpips'], n_gauss=stats['n_gauss'])
    
    if stats_fn is not None:
        with open(stats_fn, 'w') as fp:
            json.dump(stats, fp)



def animate(pipe,gs_model,frameset_train,animate_dir):
    class AnimateDataset(torch.utils.data.Dataset):
        def __init__(self, pose_sequence, betas):
            smpl_params = dict(np.load(pose_sequence))
            thetas = smpl_params["poses"][..., :72]
            transl = smpl_params["trans"] - smpl_params["trans"][0:1]
            transl += (0, 0.15, 5)
            # transl += (0, 0.15, 2.5)

            self.betas = betas
            self.thetas = torch.tensor(thetas).float()
            self.transl = torch.tensor(transl).float()

        def __len__(self):
            return len(self.transl)

        def __getitem__(self, idx):
            datum = {
                # SMPL parameters
                "betas": self.betas,
                "global_orient": self.thetas[idx:idx + 1, :3],
                "body_pose": self.thetas[idx:idx + 1, 3:],
                "transl": self.transl[idx:idx + 1],
            }
            return datum
    smpl_model = frameset_train.smpl_model
    cam = frameset_train.cam
    ###################
    contents = np.load(os.path.join('/home/yuanhai/myprogram/EdgeAvatar/data/peoplesnapshot/female-3-casual/cameras.npz'))
    K = contents["intrinsic"]
    c2w = np.linalg.inv(contents["extrinsic"])
    height = contents["height"]
    width = contents["width"]
    w2c = np.linalg.inv(c2w)

    R = w2c[:3,:3]
    T = w2c[:3, 3]

    cam = libcore.Camera()
    cam.h, cam.w = height, width
    cam.set_K(K)
    cam.R = R
    cam.setTranslation(T)

    ##################
    empty_img = np.zeros((cam.h, cam.w, 3), dtype=np.uint8)
    empty_nml = np.zeros((cam.h, cam.w, 3), dtype=np.uint8)
    viewpoint_cam = make_scene_camera(0, cam, empty_img,empty_nml)
    mesh_py3d = frameset_train.mesh_py3d
    betas = frameset_train.smpl_params['betas'][0]
    betas = betas[None,:]  #ZJU-MoCap数据集
    # 获取所有动画文件
    anim_files = [f for f in os.listdir('/home/yuanhai/myprogram/SplattingAvatar/data/anim_param') if f.endswith('.npz')]

    for anim_file in anim_files:
        anim_name = os.path.splitext(anim_file)[0]
        save_path = os.path.join(animate_dir,anim_name)
        os.makedirs(save_path, exist_ok=True)

        anim_path = os.path.join('/home/yuanhai/myprogram/SplattingAvatar/data/anim_param',anim_file)
        anim_data = AnimateDataset(anim_path,betas)
        skip = 1
        test_len = int(len(anim_data)/skip)
        for idx in tqdm(range(test_len)):
            idx = idx*skip
            pose_params = anim_data.__getitem__(idx)
            out = smpl_model(**pose_params)
            frame_mesh = mesh_py3d.update_padded(out['vertices'])
            mesh_info = {
                'mesh_verts': frame_mesh.verts_packed(),
                'mesh_norms': frame_mesh.verts_normals_packed(),
                'mesh_faces': frame_mesh.faces_packed(),
                'theta': torch.cat((pose_params['global_orient'], pose_params['body_pose']), dim=1),
            }
            gs_model.update_to_posed_mesh(mesh_info)
            render_pkg = gs_model.render_to_camera(viewpoint_cam, pipe, background='white')
            image = render_pkg['render']
            libcore.write_tensor_image(os.path.join(save_path,f'{idx:04d}.jpg'), image, rgb2bgr=True)

