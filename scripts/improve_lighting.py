import os
import cv2

def improve_brightness(input_dir, output_dir, brightness=50):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img_path = os.path.join(input_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            # 提升亮度
            bright_img = cv2.convertScaleAbs(img, alpha=1, beta=brightness)
            out_path = os.path.join(output_dir, fname)
            cv2.imwrite(out_path, bright_img)
    print("处理完成，图片已保存到：", output_dir)

# 用法示例

input_path = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/386_crop/images'  # 替换为实际的输入文件夹路径
output_path = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/386_crop/images'  # 替换为实际的输出文件夹路径

improve_brightness(input_path, output_path, brightness=50)