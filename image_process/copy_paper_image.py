import os
import shutil
import glob
import re

def collect_and_rename_eval_images(source_dir, target_dir):
    """
    从多个eval_*文件夹收集指定图片并按顺序重命名
    
    参数：
    source_dir - 包含eval_*文件夹的源目录
    target_dir - 目标输出目录
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    
    # 查找所有eval_开头的文件夹并按数字排序
    eval_folders = sorted(
        glob.glob(os.path.join(source_dir, "eval_*")),
        key=lambda x: int(re.search(r"eval_(\d+)", x).group(1))
    )
    
    # 计数器初始化
    counter = 0
    
    for folder in eval_folders:
        # 构建源文件路径
        src_path = os.path.join(folder, "render", "00456.png")
        
        if not os.path.exists(src_path):
            print(f"警告：缺失文件 {src_path}，已跳过")
            continue
        
        # 构建目标文件名
        dest_filename = f"{counter:04d}.png"
        dest_path = os.path.join(target_dir, dest_filename)
        
        # 执行复制
        shutil.copy2(src_path, dest_path)
        print(f"已复制：{src_path} -> {dest_path}")
        
        counter += 1

if __name__ == "__main__":
    # 使用示例
    source_directory = "/home/yuanhai/myprogram/SplattingAvatar/data/peoplesnapshot/male-3-casual/output-splatting/ppt/evaluate"  # 替换为实际源路径
    target_directory = "/home/data2/yuanhai/paper_images_data/ppt/training"  # 替换为实际目标路径
    
    print("开始处理...")
    collect_and_rename_eval_images(source_directory, target_directory)
    print("处理完成！")
    print(f"共处理 {len(os.listdir(target_directory))} 个文件")

# 使用说明：
# 1. 修改source_directory和target_directory为实际路径
# 2. 运行脚本，将自动完成以下操作：
#    - 创建目标目录（如果不存在）
#    - 按eval_后的数字顺序处理文件夹
#    - 跳过缺失文件的目录
#    - 生成0000.png, 0001.png等连续命名的文件