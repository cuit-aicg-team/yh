import os
import numpy as np
import open3d as o3d



# 坐标系转换矩阵：从OpenCV到OpenGL (Y轴和Z轴翻转)
CV_TO_GL = np.array([
    [1,  0,  0, 0],
    [0, -1,  0, 0],  # 翻转Y轴
    [0,  0, -1, 0],  # 翻转Z轴
    [0,  0,  0, 1]
])


# 相机内参矩阵
K = np.array([
    [2664.229745219409, 0.0, 511.7805539129703],
    [0.0, 2664.692774216014, 567.1254292628388],
    [0.0, 0.0, 1.0]
])

# 图像尺寸
WIDTH, HEIGHT = 1080, 1080

# 加载 mesh
mesh = o3d.io.read_triangle_mesh("/home/data2/yuanhai/paper_images_data/ppt/final_page/male4/mesh.obj")

####################################################
vertices = np.asarray(mesh.vertices)
vertices[:, 1] += 0.2  # 给所有顶点的Y坐标增加0.2
# 更新mesh顶点数据
mesh.vertices = o3d.utility.Vector3dVector(vertices)
# 可选：重新计算顶点法线（确保光照正确）
mesh.compute_vertex_normals()
####################################################


# 确保 mesh 有颜色（如果没有，可以手动设置）
if not mesh.has_vertex_colors():
    mesh.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色

# 创建 Open3D 渲染器（离屏渲染）
render = o3d.visualization.rendering.OffscreenRenderer(WIDTH, HEIGHT)

# 设置材质
material = o3d.visualization.rendering.MaterialRecord()
material.shader = "defaultLit"  # 使用光照

# 添加 mesh 到渲染器
render.scene.add_geometry("mesh", mesh, material)

# 设置背景色为白色
render.scene.set_background([1.0, 1.0, 1.0, 1.0])  # RGBA

# 遍历 poses 文件夹中的所有位姿文件
poses_dir = "/home/data2/yuanhai/paper_images_data/ppt/final_page/male4/poses"
output_dir = "/home/data2/yuanhai/paper_images_data/ppt/final_page/male4/render"
os.makedirs(output_dir, exist_ok=True)

for pose_file in sorted(os.listdir(poses_dir)):
    if not pose_file.endswith(".txt"):
        continue
    
    # 读取位姿矩阵（4x4）
    pose_path = os.path.join(poses_dir, pose_file)
    pose = np.loadtxt(pose_path)
    pose = np.linalg.inv(pose)

    pose = CV_TO_GL @ pose 
    # 假设pose是世界到相机的变换，需要转换为相机到世界的变换
    world_to_cam = pose
    cam_to_world = np.linalg.inv(world_to_cam)
    
    # 设置相机参数 - 修正后的投影矩阵设置方式
    render.scene.camera.set_projection(
        K,  # 内参矩阵
        0.1,  # near plane
        100.0,  # far plane
        WIDTH,  # image width
        HEIGHT  # image height
    )
    
    # 设置相机位姿
    # look_at参数：目标位置，相机位置，up向量
    render.scene.camera.look_at(
        [0, 0, 0],            # 看向原点
        cam_to_world[:3, 3],  # 相机位置
        cam_to_world[:3, 1]   # 相机up方向
    )
    
    # 渲染并保存图像
    img = render.render_to_image()
    output_path = os.path.join(output_dir, pose_file.replace("-pose.txt", ".png"))
    o3d.io.write_image(output_path, img)

print("渲染完成！")