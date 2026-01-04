#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import sys
from datetime import datetime
import numpy as np
import random
import cv2
import torch.nn as nn
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh import rasterize_meshes
import pickle


def inverse_sigmoid(x):
    return torch.log(x/(1-x))

def PILtoTorch(pil_image, resolution):
    resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.tensor(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)

def numpyToTorch(image, resolution):
    resized_image_rgb = cv2.resize(image, resolution)
    resized_image_rgb = torch.tensor(resized_image_rgb, dtype=torch.float) / 255.0
    if len(resized_image_rgb.shape) == 3:
        return resized_image_rgb.permute(2, 0, 1)
    else:
        return resized_image_rgb.unsqueeze(dim=-1).permute(2, 0, 1)

def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """

    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper

def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty

def strip_symmetric(sym):
    return strip_lowerdiag(sym)

def _build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def build_rotation(r):
    if len(r.shape) == 2:
        return _build_rotation(r)
    
    input_shape = r.shape
    R = _build_rotation(r.reshape(-1, 4))
    return R.view(*input_shape[:-1], 3, 3)

def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L

def build_scaling_rotation_tet(s, r, tet_J):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = tet_J @ (R @ L)
    return L

def safe_state(silent):
    old_f = sys.stdout
    class F:
        def __init__(self, silent):
            self.silent = silent

        def write(self, x):
            if not self.silent:
                if x.endswith("\n"):
                    old_f.write(x.replace("\n", " [{}]\n".format(str(datetime.now().strftime("%d/%m %H:%M:%S")))))
                else:
                    old_f.write(x)

        def flush(self):
            old_f.flush()

    sys.stdout = F(silent)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))

def build_quat(R):
    tr = torch.eye(3)[None,...].repeat(R.shape[0], 1, 1).to(R)
    w = torch.pow(1 + (tr * R).sum(-1).sum(-1), 0.5)/2
    x = (R[:, 2, 1] - R[:, 1, 2])/4/w
    y = (R[:, 0, 2] - R[:, 2, 0])/4/w
    z = (R[:, 1, 0] - R[:, 0, 1])/4/w
    quat = torch.stack([w, x, y, z], dim=-1)
    return quat

def sample_bary_on_triangles(num_faces, num_samples):
    sample_bary = torch.zeros(num_samples, 3)
    sample_bary[:, 0] = torch.rand(num_samples)
    sample_bary[:, 1] = torch.rand(num_samples) * (1.0 - sample_bary[:, 0])
    sample_bary[:, 2] = 1.0 - sample_bary[:, 0] - sample_bary[:, 1]
    sample_fidxs = torch.randint(0, num_faces, size=(num_samples,))

    # shuffle bary
    indices = torch.argsort(torch.rand_like(sample_bary), dim=-1)
    sample_bary = torch.gather(sample_bary, dim=-1, index=indices)

    return sample_fidxs, sample_bary

def sample_bary_on_tetrahedrons(num_faces, num_samples):
    sample_bary = torch.zeros(num_samples, 4)
    sample_bary[:, 0] = torch.rand(num_samples)
    sample_bary[:, 1] = torch.rand(num_samples) * (1.0 - sample_bary[:, 0])
    sample_bary[:, 2] = torch.rand(num_samples) * (1.0 - sample_bary[:, 0] - sample_bary[:, 1])
    sample_bary[:, 3] = 1.0 - sample_bary[:, 0] - sample_bary[:, 1] - sample_bary[:, 2]
    sample_fidxs = torch.randint(0, num_faces, size=(num_samples,))

    # shuffle bary
    indices = torch.argsort(torch.rand_like(sample_bary), dim=-1)
    sample_bary = torch.gather(sample_bary, dim=-1, index=indices)

    return sample_fidxs, sample_bary

def retrieve_verts_barycentric(vertices, faces, fidxs, barys):
    triangle_verts = vertices[faces].float()

    if len(triangle_verts.shape) == 3:
        sample_verts = torch.einsum('nij,ni->nj', triangle_verts[fidxs], barys)
    elif len(triangle_verts.shape) == 4:
        sample_verts = torch.einsum('bnij,ni->bnj', triangle_verts[:, fidxs, ...], barys)
    else:
        raise NotImplementedError
    
    return sample_verts



import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    PointLights
)
from PIL import Image
import os



import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    PointLights,
    TexturesVertex
)
from PIL import Image
import os

def render_and_save_mesh(verts: torch.Tensor,
                               faces: torch.LongTensor,
                               save_path: str):
    """
    使用固定相机参数渲染 Mesh，并保存 PNG。
    - 相机内参：fx=2664.23, fy=2664.69, cx=511.78, cy=567.13
    - 相机外参：R=I, T=0
    - 图像尺寸：1080×1080
    - 为 Mesh 添加白色顶点纹理以满足 SoftPhongShader 要求
    """
    v = verts.detach().cpu().numpy()
    f = faces.detach().cpu().numpy()
    save_path = os.path.join(save_path, 'offmesh.obj')
    with open(save_path, 'w') as fo:
        # 写顶点
        for x, y, z in v:
            fo.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        # 写面（OBJ 的面索引从 1 开始）
        for a, b, c in f:
            fo.write(f"f {a + 1} {b + 1} {c + 1}\n")
    print(f"Saved OBJ mesh to {save_path}")




#################face#######################
def quatProduct_batch(q1, q2):
    r1 = q1[:, 0]  # [B]
    r2 = q2[:, 0]
    v1 = torch.stack((q1[:, 1], q1[:, 2], q1[:, 3]), dim=-1)  # [B,3]
    v2 = torch.stack((q2[:, 1], q2[:, 2], q2[:, 3]), dim=-1)

    r = r1 * r2 - torch.sum(v1 * v2, dim=1)  # [B]
    v = r1.unsqueeze(1) * v2 + r2.unsqueeze(1) * v1 + torch.cross(v1, v2)  # [B,3]
    q = torch.stack((r, v[:, 0], v[:, 1], v[:, 2]), dim=1)

    return q


def load_binary_pickle(filepath):
    with open(filepath, 'rb') as f:
        if sys.version_info >= (3, 0):
            data = pickle.load(f, encoding='latin1')
        else:
            data = pickle.load(f)
    return data


def dict2obj(d):
    """
       将字典转换为对象
       :param d: 字典
       :return: 转换后的对象
    """
    # if isinstance(d, list):
    #     d = [dict2obj(x) for x in d]
    if not isinstance(d, dict):
        return d

    class C(object):
        pass

    o = C()
    for k in d:
        o.__dict__[k] = dict2obj(d[k])
    return o

def a_in_b_torch(a, b):
    """
        判断张量 a 的每个元素是否在张量 b 中
        :param a: 需要检查的张量
        :param b: 参考张量
        :return: 一个布尔张量，指示 a 中的元素是否在 b 中
    """
    ainb = torch.isin(a, b)
    return ainb

def face_vertices_gen(vertices, faces):
    """
       生成面片的顶点坐标
       :param vertices: [batch size, number of vertices, 3] 顶点坐标
       :param faces: [batch size, number of faces, 3] 面片索引
       :return: [batch size, number of faces, 3, 3] 每个面片的顶点坐标
    """
    assert (vertices.ndimension() == 3)
    assert (faces.ndimension() == 3)
    assert (vertices.shape[0] == faces.shape[0])

    nd = vertices.shape[2]
    bs, nv = vertices.shape[:2]
    bs, nf = faces.shape[:2]
    device = vertices.device
    faces = faces + (torch.arange(bs, dtype=torch.int32).to(device) * nv)[:, None, None]
    vertices = vertices.reshape((bs * nv, nd))
    # pytorch only supports long and byte tensors for indexing
    return vertices[faces.long()]


class Pytorch3dRasterizer(nn.Module):
    """
    基于 Pytorch3d 的光栅化器
    注意：
        x, y, z 在图像空间中是归一化的
        目前仅支持渲染正方形图像
    """

    def __init__(self, image_size=224):
        """
           初始化光栅化器
           :param image_size: 图像的大小（假设图像是正方形的）
        """
        super().__init__()
        self.raster_settings_dict = {
            'image_size': image_size,  # 图像大小
            'blur_radius': 0.0,  # 模糊半径
            'faces_per_pixel': 1,  # 每个像素的面片数量
            'bin_size': None,  # bin 的大小
            'max_faces_per_bin': None,  # 每个 bin 中的最大面片数量
            'perspective_correct': False,  # 是否进行透视校正
        }
        self.raster_settings = dict2obj(self.raster_settings_dict)

    def forward(self, vertices, faces, attributes=None):
        """
           前向传播，执行光栅化过程
           :param vertices: 顶点坐标
           :param faces: 面片索引
           :param attributes: 顶点属性
           :return: 光栅化后的像素值、像素到面片的映射、重心坐标
        """
        fixed_vertices = vertices.clone()
        fixed_vertices[..., :2] = -fixed_vertices[..., :2]  # 反转 x 和 y 方向
        meshes_screen = Meshes(verts=fixed_vertices.float(), faces=faces.long())
        raster_settings = self.raster_settings
        (pix_to_face, #每个像素处的面片索引
         zbuf, #包含每个像素处最近面片的 NDC z 坐标
         bary_coords,#包含每个像素处最近面片的UV坐标
         dists #表示每个像素到面片的签名欧几里得距离
         ) = rasterize_meshes(
            meshes_screen,   #网格信息
            image_size=raster_settings.image_size,   #图片大小
            blur_radius=raster_settings.blur_radius,  #模糊半径
            faces_per_pixel=raster_settings.faces_per_pixel, #决定了每个像素保留多少个最近的面片
            bin_size=raster_settings.bin_size,   #Coarse-to-fine 光栅化的 bin 大小。会根据输入数据启发式地选择。影响光栅化的效率。
            max_faces_per_bin=raster_settings.max_faces_per_bin,
            perspective_correct=raster_settings.perspective_correct,  #根据透视相机的设置来校正像素的重心坐标
        )

        vismask = (pix_to_face > -1).float()  # 生成可见掩码
        D = attributes.shape[-1]
        attributes = attributes.clone()
        attributes = attributes.view(attributes.shape[0] * attributes.shape[1], 3, attributes.shape[-1])
        N, H, W, K, _ = bary_coords.shape
        mask = pix_to_face == -1  # 生成掩码，标记无效像素
        pix_to_face = pix_to_face.clone()  #对 pix_to_face 进行克隆，并将无效像素的面片索引设置为 0
        pix_to_face[mask] = 0
        idx = pix_to_face.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
        pixel_face_vals = attributes.gather(0, idx).view(N, H, W, K, 3, D)
        pixel_vals = (bary_coords[..., None] * pixel_face_vals).sum(dim=-2)
        pixel_vals[mask] = 0  # 替换输出中的掩码值
        pixel_vals = pixel_vals[:, :, :, 0].permute(0, 3, 1, 2)
        pixel_vals = torch.cat([pixel_vals, vismask[:, :, :, 0][:, None, :, :]], dim=1)

        return pixel_vals, pix_to_face, bary_coords  # 返回像素值、像素到面片的映射和UV坐标

    def extra_repr(self):
        """
          提供光栅化器的额外描述信息
          :return: 描述字符串
        """
        return '{image_size}px, blur_radius={blur_radius}, faces_per_pixel={faces_per_pixel}'.format(
            **self.raster_settings_dict)


class Embedder(nn.Module):
    def __init__(self, N_freqs, input_dims=3, include_input=True) -> None:
        """
               初始化嵌入器
               :param N_freqs: 嵌入的频率数量
               :param input_dims: 输入的维度
               :param include_input: 是否包含原始输入
        """
        super().__init__()
        self.log_sampling = True  # 是否使用对数采样
        self.periodic_fns = [torch.sin, torch.cos]  # 频率函数
        self.max_freq = N_freqs - 1  # 最大频率
        self.N_freqs = N_freqs  # 总频率数量
        self.include_input = include_input  # 是否包含原始输入
        self.input_dims = input_dims  # 输入维度
        embed_fns = []
        if self.include_input:
            embed_fns.append(lambda x: x)  # 包含原始输入

        if self.log_sampling:
            freq_bands = 2. ** torch.linspace(0., self.max_freq, steps=self.N_freqs)  # 对数频率带
        else:
            freq_bands = torch.linspace(2. ** 0., 2. ** self.max_freq, steps=self.N_freqs)  # 线性频率带

        for freq in freq_bands:
            for p_fn in self.periodic_fns:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))  # 嵌入函数
        self.embed_fns = embed_fns
        self.dim_embeded = self.input_dims * len(self.embed_fns)  # 嵌入维度

    def forward(self, inputs, alpha = 10.):
        """
            前向传播，将输入映射到嵌入空间
            :param inputs: 输入张量
            :param alpha: 控制嵌入的平滑度
        """
        output = torch.cat([fn(inputs) for fn in self.embed_fns], 2)
        start = 0
        # print(alpha)
        # if self.include_input:
        #     start = 1
        # for i in range(output.shape[1]//2):
        #     output[:, (2*i+start)*self.input_dims:(2*(i+1)+start)*self.input_dims] *= (1-math.cos(math.pi*(max(min(alpha-i, 1.), 0.))))*.5
        return output


def depths_to_points(view, depthmap):
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, (W) / 2],
        [0, H / 2, 0, (H) / 2],
        [0, 0, 0, 1]]).float().cuda().T
    projection_matrix = c2w.T @ view.full_proj_transform
    intrins = (projection_matrix @ ndc2pix)[:3, :3].T

    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(),
                                    indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3, :3].T
    rays_o = c2w[:3, 3]
    points = depthmap.reshape(-1, 1) * rays_d + rays_o
    return points



def depth_to_normal(view, depth):
    """
        view: view camera
        depth: depthmap
    """
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


