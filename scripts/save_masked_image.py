import os
from PIL import Image

def apply_masks(masks_dir, images_dir, output_dir):
    """
    将mask应用到对应的image上并保存结果
    :param masks_dir: 存放mask的目录 (格式mask_xxxx.png)
    :param images_dir: 存放原图的目录 (格式image_xxxx.png)
    :param output_dir: 输出目录
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 批量处理mask
    for mask_filename in os.listdir(masks_dir):
        # 检查文件名格式
        if not mask_filename.startswith('mask_') or not mask_filename.endswith('.png'):
            continue

        # 解析序号
        try:
            sequence_num = mask_filename.split('_')[1].split('.')[0]
            image_filename = f"image_{sequence_num}.png"
        except IndexError:
            print(f"跳过非法文件名: {mask_filename}")
            continue

        # 构建完整文件路径
        mask_path = os.path.join(masks_dir, mask_filename)
        image_path = os.path.join(images_dir, image_filename)
        output_path = os.path.join(output_dir, f"image_{sequence_num}.png")

        # 检查对应原图是否存在
        if not os.path.exists(image_path):
            print(f"找不到匹配的原图: {image_filename}")
            continue

        # 执行掩膜操作
        try:
            # 打开图像 (转换为RGBA确保透明度支持)
            img = Image.open(image_path).convert('RGBA')
            mask = Image.open(mask_path).convert('L')  # 转换为灰度图

            # 尺寸一致性检查
            if img.size != mask.size:
                print(f"尺寸不匹配 {mask_filename}，自动调整mask尺寸")
                mask = mask.resize(img.size)

            # 创建带透明通道的结果图像
            result = Image.new('RGBA', img.size)
            result.paste(img, (0, 0), mask)  # 使用mask作为alpha通道

            # 保存结果 (优化PNG压缩)
            result.save(output_path, optimize=True, compress_level=9)
            print(f"生成：{output_path}")

        except Exception as e:
            print(f"处理失败 {sequence_num}: {str(e)}")

if __name__ == "__main__":
    # 配置路径
    config = {
        "masks_dir": "/home/yuanhai/myprogram/EdgeAvatar/data/peoplesnapshot/male-4-casual/masks",    # 修改为你的mask目录
        "images_dir": "/home/yuanhai/myprogram/EdgeAvatar/data/peoplesnapshot/male-4-casual/images",  # 修改为你的原图目录
        "output_dir": "/home/yuanhai/myprogram/EdgeAvatar/data/exp_anim_with_face/Flashcpkt/male4/full_images"  # 输出目录
    }

    # 执行处理
    apply_masks(**config)
    print("处理完成，结果保存在:", os.path.abspath(config["output_dir"]))