import os
import shutil
import re


def replace_masks(mask1_dir, mask2_dir):
    """
    该函数用于将mask1文件夹中的图片替换为mask2文件夹中对应序号的图片
    同时维持mask1中图片的原始命名格式

    参数:
    mask1_dir (str): 原始mask图片所在的文件夹路径
    mask2_dir (str): 新mask图片所在的文件夹路径
    """
    # 确认两个文件夹都真实存在
    if not os.path.exists(mask1_dir):
        print(f"错误：找不到文件夹 {mask1_dir}")
        return
    if not os.path.exists(mask2_dir):
        print(f"错误：找不到文件夹 {mask2_dir}")
        return

    # 对mask1文件夹中的所有文件进行遍历
    for filename in os.listdir(mask1_dir):
        # 只处理png格式的文件
        if not filename.endswith('.png'):
            continue

        # 从mask1的文件名里提取序号
        # 例如：00000000.png 提取出 0
        match = re.search(r'\d+', filename)
        if not match:
            print(f"警告：无法从文件名 {filename} 中提取序号，将跳过此文件")
            continue

        num_str = match.group(0)
        try:
            # 把提取到的字符串序号转换为整数
            idx = int(num_str)
        except ValueError:
            print(f"警告：从 {filename} 提取的序号不是有效的整数，将跳过此文件")
            continue

        # 构建mask2中对应的文件名
        # 例如：序号0对应的文件是 mask_0000.png
        mask2_filename = f"mask_{idx:04d}.png"
        mask2_path = os.path.join(mask2_dir, mask2_filename)

        # 检查mask2中对应的文件是否存在
        if not os.path.exists(mask2_path):
            print(f"警告：在 {mask2_dir} 中找不到对应的文件 {mask2_filename}，将跳过替换")
            continue

        # 构建mask1中文件的完整路径
        mask1_path = os.path.join(mask1_dir, filename)

        # 进行替换操作
        try:
            print(f"正在将 {mask1_path} 替换为 {mask2_path}")
            # 先删除原文件
            os.remove(mask1_path)
            # 复制新文件，保持原文件名
            shutil.copy2(mask2_path, mask1_path)
            print(f"替换完成：{filename}")
        except Exception as e:
            print(f"错误：替换 {filename} 时出现异常: {str(e)}")


if __name__ == "__main__":
    # 在此处设置你的文件夹路径
    mask1_dir = "/home/yuanhai/myprogram/AnewExpDir/GaussianAvatar/data/ourdata/male-3-casual/train/masks"  # 示例：/home/user/mask1
    mask2_dir = "/home/yuanhai/myprogram/EdgeAvatar/data/new_people/male-3-casual/masks"  # 示例：/home/user/mask2

    # 执行替换操作
    replace_masks(mask1_dir, mask2_dir)
    print("所有替换操作已完成！")