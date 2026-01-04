import os
import json
import numpy as np

def convert_json_folder_to_npy(src_folder, dst_folder):
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)
    json_files = sorted([f for f in os.listdir(src_folder) if f.endswith('.json')])
    print(f"开始处理点云json文件夹: {src_folder}, 共{len(json_files)}个文件")
    for i, json_file in enumerate(json_files):
        json_path = os.path.join(src_folder, json_file)
        with open(json_path, 'r') as f:
            data = json.load(f)
        # 支持两种格式：整个文件是list或dict
        if isinstance(data, list):
            vertices = data[0]['vertices']
        elif isinstance(data, dict):
            vertices = data['vertices']
        else:
            raise ValueError('未知的json格式')
        arr = np.array(vertices, dtype=np.float32)
        assert arr.shape == (6890, 3), f"{json_file} 点云shape不为(6890,3): {arr.shape}"
        idx = int(json_file.split('.')[0])
        npy_path = os.path.join(dst_folder, f"{idx}.npy")
        np.save(npy_path, arr, allow_pickle=True)
        print(f"[{i+1}/{len(json_files)}] 已保存: {npy_path}")

def convert_param_json_folder_to_npy(src_folder, dst_folder):
    """
    将参数json文件转换为dict格式，包含'poses', 'Rh', 'Th', 'shapes'，每个为ndarray，保存为npy文件
    """
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)
    json_files = sorted([f for f in os.listdir(src_folder) if f.endswith('.json')])
    print(f"开始处理参数json文件夹: {src_folder}, 共{len(json_files)}个文件")
    for i, json_file in enumerate(json_files):
        json_path = os.path.join(src_folder, json_file)
        with open(json_path, 'r') as f:
            data = json.load(f)
        ann = data['annots'][0]
        result = {
            'poses': np.array(ann['poses'], dtype=np.float32).reshape(1, 72),
            'Rh': np.array(ann['Rh'], dtype=np.float32).reshape(1, 3),
            'Th': np.array(ann['Th'], dtype=np.float32).reshape(1, 3),
            'shapes': np.array(ann['shapes'], dtype=np.float32).reshape(1, 10)
        }
        idx = int(json_file.split('.')[0])
        npy_path = os.path.join(dst_folder, f"{idx}.npy")
        np.save(npy_path, result, allow_pickle=True)
        print(f"[{i+1}/{len(json_files)}] 已保存: {npy_path}")



name_num = '387'

src_folder = r'/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/my_'+name_num+'/easymocap/output-smpl-3d/vertices'  # 修改为你的json文件夹路径
dst_folder = r'/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/processed/pre_processed/CoreView_'+name_num+'/new_vertices'  # 修改为你要保存npy的文件夹路径
convert_json_folder_to_npy(src_folder, dst_folder)

src_folder = r'/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/my_'+name_num+'/easymocap/output-smpl-3d/smplfull'  # 修改为你的json文件夹路径
dst_folder = r'/home/data2/yuanhai/yuanhaidata/ZJU_Mocap/processed/pre_processed/CoreView_'+name_num+'/new_params'  # 修改为你要保存npy的文件夹路径
convert_param_json_folder_to_npy(src_folder, dst_folder)
