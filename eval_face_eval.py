import os
import torch
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from model.splatting_avatar_model import SplattingAvatarModel
from model.loss_base import run_testing
from dataset.dataset_helper import make_frameset_data, make_dataloader
from scene.dataset_readers import make_scene_camera
from gaussian_renderer import network_gui
from model import libcore
from tqdm import tqdm
from model.FlashAvatar.deform_model import Deform_Model
from model.FlashAvatar.face_gaussian import FaceGaussianModel
from model import libcore
import pandas as pd
import cv2
from utils.metrics import img_mse, img_ssim, img_psnr, perceptual



def make_face_camera(check_point_path,image_path=None,mask_path =None):
    payload = torch.load(check_point_path)
    flame_params = payload['flame']
    opencv = payload['opencv']
    w2c = np.eye(4)
    w2c[:3, :3] = opencv['R'][0]
    w2c[:3, 3] = opencv['t'][0]
    head_shape=flame_params['shape']
    exp_param = flame_params['exp']
    eyes_pose = flame_params['eyes']
    eyelids = flame_params['eyelids']
    jaw_pose = flame_params['jaw']
    cam = libcore.Camera()
    [cam.h, cam.w] =payload['img_size']
    cam.fx = opencv['K'][0][0,0]
    cam.fy = opencv['K'][0][1,1]
    cam.cx = opencv['K'][0][0,2]
    cam.cy = opencv['K'][0][1,2]
    cam.R = w2c[:3, :3]
    cam.setTranslation(w2c[:3, 3])

    empty_img = np.zeros((cam.h, cam.w, 3), dtype=np.uint8)
    empty_nml = np.zeros((cam.h, cam.w, 3), dtype=np.uint8)
    if image_path is not None:
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        image = np.concatenate([image, mask[:, :, None]], axis=-1)
        viewpoint_cam = make_scene_camera(0, cam, image, image_path = image_path)
    else:
        viewpoint_cam = make_scene_camera(0, cam, empty_img,empty_nml)



    flame_params = {}
    flame_params['shape'] = head_shape
    flame_params['exp'] = exp_param
    flame_params['eyes'] = eyes_pose
    flame_params['eyelids'] = eyelids
    flame_params['jaw'] = jaw_pose

    return viewpoint_cam,flame_params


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



# altered from InstantAvatar
# https://github.com/tijiang13/InstantAvatar/blob/master/animate.py
class AnimateDataset(torch.utils.data.Dataset):
    def __init__(self, pose_sequence, betas):
        smpl_params = dict(np.load(pose_sequence))

        thetas = smpl_params["poses"][..., :72]
        transl = smpl_params["trans"] - smpl_params["trans"][0:1]
        transl += (0, 0.15, 5)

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
            "theta" : self.thetas[idx:idx + 1]
        }
        return datum

def numpyToTorch(image):
    # resized_image_rgb = cv2.resize(image)
    resized_image_rgb = torch.tensor(image, dtype=torch.float) / 255.0
    if len(resized_image_rgb.shape) == 3:
        return resized_image_rgb.permute(2, 0, 1)
    else:
        return resized_image_rgb.unsqueeze(dim=-1).permute(2, 0, 1)


##################################################
if __name__ == '__main__':
    parser = ArgumentParser(description='SplattingAvatar Evaluation')
    parser.add_argument('--ip', type=str, default='127.0.0.1')
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--dat_dir', type=str, required=True)
    parser.add_argument('--configs', type=lambda s: [i for i in s.split(';')],
                        required=True, help='path to config file')
    parser.add_argument('--pc_dir', type=str, default=None)
    parser.add_argument('--anim_fn', type=str, required=True)
    parser.add_argument('--face_param', type=str, required=True)
    args, extras = parser.parse_known_args()

    # load model and training config
    config = libcore.load_from_config(args.configs, cli_args=extras)

    #-------------------------------------------------------------------------#
    #初始化身体模型
    config.dataset.dat_dir = args.dat_dir
    frameset_train = make_frameset_data(config.dataset, split='train')
    frameset_test = make_frameset_data(config.dataset, split='test')
    dataloader = make_dataloader(frameset_test, shuffle=False)



    smpl_model = frameset_train.smpl_model
    cam = frameset_train.cam
    empty_img = np.zeros((cam.h, cam.w, 3), dtype=np.uint8)
    viewpoint_cam = make_scene_camera(0, cam, empty_img)
    mesh_py3d = frameset_train.mesh_py3d

    # anim
    betas = frameset_train.smpl_params['betas']

    # output dir
    subject = Path(args.dat_dir).stem
    out_dir = os.path.join(Path(args.anim_fn).parent,'face_fusion', f'eval_{subject}')
    # out_dir = os.path.join(Path(args.anim_fn).parent,'best_eval_noface', f'eval_{subject}')
    os.makedirs(os.path.join(out_dir, f'render'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, f'compare'), exist_ok=True)

    pipe = config.pipe
    gs_model = SplattingAvatarModel(config.model, verbose=True)
    ply_fn = os.path.join(args.pc_dir, 'point_cloud.ply')
    gs_model.load_ply(ply_fn)
    embed_fn = os.path.join(args.pc_dir, 'embedding.json')
    van_fn = os.path.join(args.pc_dir, 'offsetNet_weights.pth')
    gs_model.load_from_embedding(embed_fn,van_fn)
    #-------------------------------------------------------------------------#


    ####################################---------------------------------------
    #初始化面部模型
    ## deform model
    DeformModel = Deform_Model('cuda').to('cuda')
    DeformModel.training_setup()
    DeformModel.eval()
    facegaussians = FaceGaussianModel(3)
    facegaussians.training_setup()
    # if args.checkpoint:
    # / home / yuanhai / myprogram / SplattingAvatarEdit / data / peoplesnapshot / female - 4 - casual / facedata / log / ckpt / chkpnt140000.pth

    (model_params, gauss_params, first_iter) = torch.load(os.path.join(args.face_param,'nosuperlog','ckpt','chkpnt30000.pth'))

    # (model_params, gauss_params, first_iter) = torch.load('/home/yuanhai/myprogram/SplattingAvatarEdit/data/peoplesnapshot/female-3-casual/facedata/log/ckpt/chkpnt15000.pth')


    DeformModel.restore(model_params)
    facegaussians.restore(gauss_params)
    cam,face_param= make_face_camera(os.path.join(args.face_param,'checkpoint','00001.frame') )

    codedict = {}
    codedict['shape'] = face_param['shape']  # scene.shape_param.to(args.device)  #人头的体态
    DeformModel.example_init(codedict)  # 形变网络初始化体态，UV光栅化
    ########################################-----------------------------------------------



    check_point_path = os.path.join(args.face_param,'checkpoint')
    crop_box_df = pd.read_csv(os.path.join(args.face_param, 'crop_info.csv'))
    # 裁剪信息字典
    crop_info = {}
    cpkt_idx = {}
    # 遍历每一行，提取裁剪框信息
    for index, row in crop_box_df.iterrows():
        image_name = row['Image_Name']
        idx = row['Index']
        x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
        crop_info[image_name] = [x1, y1, x2, y2]
        cpkt_idx[image_name] = idx
    ################################################## Render ##################################################

    data_iterator = iter(dataloader)
    face_empty_img = np.zeros((512, 512, 3), dtype=np.uint8)
    psnr_full = 0
    ssim_full = 0
    lpips_full = 0
    count = 0


    face_psnr_full = 0
    face_ssim_full = 0
    face_lpips_full = 0
    face_count = 0


    num_frames = len(frameset_test)
    pbar = tqdm(range(num_frames))
    dist_count = 0
    gs_dist = 0
    for idx in pbar:
        try:
            batches = next(data_iterator)
        except:
            data_iterator = iter(dataloader)
            batches = next(data_iterator)

        #---------------------GS Body Render-----------------------#
        batch = batches[0]
        frm_idx = batch['frm_idx']
        scene_cameras = batch['scene_cameras']
        gs_model.update_to_posed_mesh(batch['mesh_info'])
        viewpoint_cam = scene_cameras[0].cuda()
        render_pkg = gs_model.render_to_camera(viewpoint_cam, pipe, background='white')
        body_image = render_pkg['render']
        gt_image = render_pkg['gt_image']
        body_mask=render_pkg['gt_alpha_mask']
        #----------------------------------------------------------#

        #####---------------------------------------------------####
        save_image_name =  'image_'+str(int(frm_idx)).zfill(4) + '.png'
        if save_image_name in crop_info:
            fidx = cpkt_idx[save_image_name]
            check_point = os.path.join(check_point_path, str(int(fidx)).zfill(5) + '.frame')

            # viewpoint_cam,flame_params = make_face_camera(check_point,image_path=os.path.join(args.face_param,'nosuperimgs/test',str(int(fidx)).zfill(5) + '.jpg'),
            #                                               mask_path=os.path.join(args.face_param, 'parsing', f'{str(int(fidx)).zfill(5)}_only_face3.png'))
            viewpoint_cam,flame_params = make_face_camera(check_point,image_path=os.path.join(args.face_param,'nosuperimgs/test',str(int(fidx)).zfill(5) + '.jpg'),
                                                          mask_path=os.path.join(args.face_param, 'parsing', f'{str(int(fidx)).zfill(5)}_neckhead.png'))
            codedict['expr'] = torch.from_numpy(flame_params['exp']).to('cuda')
            codedict['eyes_pose'] = torch.from_numpy(flame_params['eyes']).to('cuda')
            codedict['eyelids'] = torch.from_numpy(flame_params['eyelids']).to('cuda')
            codedict['jaw_pose'] = torch.from_numpy(flame_params['jaw']).to('cuda')

            verts_final, rot_delta, scale_coef = DeformModel.decode(codedict)
            facegaussians.update_xyz_rot_scale(verts_final[0], rot_delta[0], scale_coef[0])
            render_pkg = facegaussians.render_to_camera(viewpoint_cam, pipe, background='white')
            face_render = render_pkg['render']
            face_gt_image = render_pkg['gt_image']
            face_gt_alpha_mask = render_pkg['gt_alpha_mask']
            background = torch.tensor([1, 1, 1], dtype=torch.float32, device='cuda')
            face_render = face_render * face_gt_alpha_mask + background[:, None, None] * (1 - face_gt_alpha_mask)



            ##########################################
            # 最终修复版（处理CUDA、梯度、设备一致性）
            x1, y1, x2, y2 = crop_info[save_image_name]
            mask = (cv2.resize(
                cv2.imread(os.path.join(args.face_param, 'parsing', f'{str(int(fidx)).zfill(5)}_neckhead.png'), 0),
                (512, 512)) > 0).astype(np.float32)


            body_image = body_image.permute(1, 2, 0).detach().cpu().numpy()
            gt_image = gt_image.permute(1, 2, 0).detach().cpu().numpy()
            body_mask = body_mask.permute(1, 2, 0).detach().cpu().numpy()[:, :, 0]



            body_mask = body_mask[y1:y2, x1:x2]
            body_mask = cv2.resize(body_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
            body_mask [body_mask > 0] = 1
            tem_mask = (body_mask == 1) & (mask == 1)




            body_image =  body_image[y1:y2, x1:x2]
            body_image = cv2.resize(body_image,(512,512))

            body_image[tem_mask==0] = 1
            body_image =torch.from_numpy(body_image).permute(2, 0, 1).float().to('cuda')


            gt_image = gt_image[y1:y2, x1:x2]
            gt_image = cv2.resize(gt_image,(512,512))
            gt_image[tem_mask == 0] = 1
            gt_image =torch.from_numpy(gt_image).permute(2, 0, 1).float().to('cuda')
            ##########################################face###############################
            face_render = face_render.permute(1, 2, 0).detach().cpu().numpy()
            face_gt_image = face_gt_image.permute(1, 2, 0).detach().cpu().numpy()


            face_render[tem_mask==0] = 1
            face_gt_image[tem_mask==0] = 1
            face_gt_image =torch.from_numpy(face_gt_image).permute(2, 0, 1).float().to('cuda')
            face_render =torch.from_numpy(face_render).permute(2, 0, 1).float().to('cuda')







            face_rmse = img_mse(face_render[None, ...], face_gt_image[None, ...], mask=None, error_type='rmse', use_mask=False)
            face_ssim = img_ssim(face_render[None, ...], face_gt_image[None, ...])
            face_psnr = img_psnr(face_render[None, ...], face_gt_image[None, ...], rmse=face_rmse)
            face_lpips = perceptual(face_render[None, ...], face_gt_image[None, ...], mask=None, use_mask=False)

            face_psnr_full +=  face_psnr.item()
            face_ssim_full +=  face_ssim.item()
            face_lpips_full += face_lpips.item()



            _rmse = img_mse(body_image[None, ...], face_gt_image[None, ...], mask=None, error_type='rmse', use_mask=False)
            _ssim = img_ssim(body_image[None, ...], face_gt_image[None, ...])
            _psnr = img_psnr(body_image[None, ...], face_gt_image[None, ...], rmse=_rmse)
            _lpips = perceptual(body_image[None, ...], face_gt_image[None, ...], mask=None, use_mask=False)

            psnr_full += _psnr.item()
            ssim_full += _ssim.item()
            lpips_full += _lpips.item()
            count += 1
            face_count+=1


            compare_face = visualize_compare(face_gt_image, face_render, face_psnr.item(), face_ssim.item(), face_lpips.item())
            compare_body = visualize_compare(face_gt_image, body_image, _psnr.item(), _ssim.item(), _lpips.item())
            compare_gt = visualize_compare(face_gt_image, face_gt_image, _psnr.item(), _ssim.item(), _lpips.item())
            compare = np.concatenate([compare_face, compare_body,compare_gt], axis=1)


            path = os.path.join(out_dir, '/home/yuanhai/myprogram/EdgeAvatar/test',subject,'compare')
            path2 = os.path.join(out_dir, '/home/yuanhai/myprogram/EdgeAvatar/test',subject,'render')
            os.makedirs(path, exist_ok=True)
            os.makedirs(path2, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, path, f'{frm_idx:05d}.png'), compare)
            libcore.write_tensor_image(os.path.join(path2, f'face_{frm_idx:05d}.png'), face_render, rgb2bgr=True)
            libcore.write_tensor_image(os.path.join(path2, f'face_gt{frm_idx:05d}.png'), face_gt_image, rgb2bgr=True)
            libcore.write_tensor_image(os.path.join(path2, f'fbody_gt{frm_idx:05d}.png'), gt_image, rgb2bgr=True)
            libcore.write_tensor_image(os.path.join(path2, f'fbody_{frm_idx:05d}.png'), body_image, rgb2bgr=True)


            print(
                f'[Iter {count}] face: psnr={face_psnr.item():.4f}, ssim={face_ssim.item():.4f}, lpips={face_lpips.item():.4f} | '
                f'noface: psnr={_psnr.item():.4f}, ssim={_ssim.item():.4f}, lpips={_lpips.item():.4f}')

    # 最终打印平均指标
    print(f'\nFinal Average:')
    print(
        f'face (count={face_count}): psnr={face_psnr_full / face_count:.4f}, ssim={face_ssim_full / face_count:.4f}, lpips={face_lpips_full / face_count:.4f}')
    print(
        f'noface (count={count}): psnr={psnr_full / count:.4f}, ssim={ssim_full / count:.4f}, lpips={lpips_full / count:.4f}')

    # libcore.write_tensor_image(os.path.join(out_dir,'render', f'{frm_idx:04d}.png'), body_image, rgb2bgr=True)
        # compare = visualize_compare(gt_image, body_image, _psnr.item(), _ssim.item(), _lpips.item())
        # cv2.imwrite(os.path.join(out_dir,'compare', f'{frm_idx:05d}.png'), compare)



    print('[done]')

