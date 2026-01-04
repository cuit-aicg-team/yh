import cv2
import numpy as np
import os
from pathlib import Path
import argparse

class InteractiveCropper:
    def __init__(self):
        self.drawing = False
        self.start_x = -1
        self.start_y = -1
        self.end_x = -1
        self.end_y = -1
        self.crop_box = None
        self.original_image = None
        self.display_image = None
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_x = x
            self.start_y = y
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                # 创建临时图像显示矩形
                temp_img = self.original_image.copy()
                cv2.rectangle(temp_img, (self.start_x, self.start_y), (x, y), (0, 255, 0), 2)
                cv2.imshow('Select Crop Area', temp_img)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_x = x
            self.end_y = y
            
            # 确保坐标顺序正确
            x1 = min(self.start_x, self.end_x)
            y1 = min(self.start_y, self.end_y)
            x2 = max(self.start_x, self.end_x)
            y2 = max(self.start_y, self.end_y)
            
            self.crop_box = (x1, y1, x2, y2)
            
            # 绘制最终矩形
            cv2.rectangle(self.original_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow('Select Crop Area', self.original_image)
            
            print(f"Selected crop area: ({x1}, {y1}) to ({x2}, {y2})")
            print("Press 'c' to confirm, 'r' to reset, or 'q' to quit")
    
    def select_crop_area(self, image_path):
        """让用户在第一张图片上选择裁剪区域"""
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise ValueError(f"Cannot load image: {image_path}")
            
        self.display_image = self.original_image.copy()
        
        cv2.namedWindow('Select Crop Area', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Select Crop Area', self.mouse_callback)
        cv2.imshow('Select Crop Area', self.display_image)
        
        print("请在图片上拖拽鼠标选择裁剪区域")
        print("按 'c' 确认选择, 'r' 重置选择, 'q' 退出")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c'):  # 确认
                if self.crop_box is not None:
                    cv2.destroyAllWindows()
                    return self.crop_box
                else:
                    print("请先选择裁剪区域!")
                    
            elif key == ord('r'):  # 重置
                self.crop_box = None
                self.original_image = cv2.imread(image_path)
                cv2.imshow('Select Crop Area', self.original_image)
                print("选择已重置，请重新选择裁剪区域")
                
            elif key == ord('q'):  # 退出
                cv2.destroyAllWindows()
                return None

def crop_images(input_dir, output_dir, crop_box):
    """根据裁剪框裁剪所有图片"""
    os.makedirs(output_dir, exist_ok=True)
    x1, y1, x2, y2 = crop_box
    
    image_files = sorted([f for f in os.listdir(input_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"开始裁剪 {len(image_files)} 张图片...")
    
    for img_file in image_files:
        img_path = os.path.join(input_dir, img_file)
        img = cv2.imread(img_path)
        
        if img is not None:
            # 裁剪图片
            cropped_img = img[y1:y2, x1:x2]
            
            # 保存裁剪后的图片
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, cropped_img)
            
    print(f"图片裁剪完成，保存到: {output_dir}")

def crop_masks(input_dir, output_dir, crop_box):
    """根据裁剪框裁剪所有mask"""
    if not os.path.exists(input_dir):
        print(f"Mask目录不存在: {input_dir}")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    x1, y1, x2, y2 = crop_box
    
    mask_files = sorted([f for f in os.listdir(input_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"开始裁剪 {len(mask_files)} 张mask...")
    
    for mask_file in mask_files:
        mask_path = os.path.join(input_dir, mask_file)
        mask = cv2.imread(mask_path)
        
        if mask is not None:
            # 检查mask的维度并转换为单通道灰度图
            if len(mask.shape) == 3:
                # 如果是3通道，转换为灰度图
                mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                # 如果已经是单通道
                mask_gray = mask
            
            # 裁剪mask
            cropped_mask = mask_gray[y1:y2, x1:x2]
            
            # 确保保存为单通道灰度图像
            output_path = os.path.join(output_dir, mask_file)
            cv2.imwrite(output_path, cropped_mask)
            
            # 验证保存的mask维度
            saved_mask = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
            print(f"处理 {mask_file}: 原始形状 {mask.shape} -> 裁剪后形状 {cropped_mask.shape} -> 保存后形状 {saved_mask.shape}")
            
    print(f"Mask裁剪完成，保存到: {output_dir}")

def update_camera_params(camera_file, output_file, crop_box, original_width, original_height):
    """根据裁剪区域更新相机参数"""
    # 加载原始相机参数
    camera_data = np.load(camera_file)
    intrinsic = camera_data['intrinsic'].copy()
    extrinsic = camera_data['extrinsic'].copy()
    
    x1, y1, x2, y2 = crop_box
    
    # 更新内参矩阵
    # 主点坐标需要减去裁剪偏移
    intrinsic[0, 2] -= x1  # cx
    intrinsic[1, 2] -= y1  # cy
    
    # 新的图像尺寸
    new_width = x2 - x1
    new_height = y2 - y1
    
    # 保存更新后的相机参数
    np.savez(output_file,
             intrinsic=intrinsic,
             extrinsic=extrinsic,
             height=np.array(new_height),
             width=np.array(new_width))
    
    print(f"相机参数已更新并保存到: {output_file}")
    print(f"原始图像尺寸: {original_width} x {original_height}")
    print(f"裁剪后尺寸: {new_width} x {new_height}")
    print(f"裁剪区域: ({x1}, {y1}) 到 ({x2}, {y2})")
    
    # 打印相机参数变化
    print("\n相机内参变化:")
    print(f"原始主点: ({camera_data['intrinsic'][0,2]:.2f}, {camera_data['intrinsic'][1,2]:.2f})")
    print(f"新的主点: ({intrinsic[0,2]:.2f}, {intrinsic[1,2]:.2f})")

def main():
    parser = argparse.ArgumentParser(description='交互式图片裁剪工具')
    parser.add_argument('--images_dir', type=str, required=True, help='输入图片目录')
    parser.add_argument('--masks_dir', type=str, help='输入mask目录')
    parser.add_argument('--camera_file', type=str, required=True, help='相机参数文件(.npz)')
    parser.add_argument('--output_dir', type=str, required=True, help='输出根目录')
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.exists(args.images_dir):
        print(f"图片目录不存在: {args.images_dir}")
        return
        
    if not os.path.exists(args.camera_file):
        print(f"相机参数文件不存在: {args.camera_file}")
        return
    
    # 获取第一张图片
    image_files = sorted([f for f in os.listdir(args.images_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not image_files:
        print("图片目录中没有找到图片文件")
        return
    
    first_image = os.path.join(args.images_dir, image_files[0])
    
    # 获取原始图像尺寸
    img = cv2.imread(first_image)
    original_height, original_width = img.shape[:2]
    
    # 交互式选择裁剪区域
    cropper = InteractiveCropper()
    crop_box = cropper.select_crop_area(first_image)
    
    if crop_box is None:
        print("用户取消操作")
        return
    
    # 创建输出目录
    output_images_dir = os.path.join(args.output_dir, 'images')
    output_camera_file = os.path.join(args.output_dir, 'cameras.npz')
    
    # 裁剪图片
    crop_images(args.images_dir, output_images_dir, crop_box)
    
    # 裁剪masks（如果存在）
    if args.masks_dir and os.path.exists(args.masks_dir):
        output_masks_dir = os.path.join(args.output_dir, 'masks')
        crop_masks(args.masks_dir, output_masks_dir, crop_box)
    
    # 更新相机参数
    update_camera_params(args.camera_file, output_camera_file, crop_box, 
                        original_width, original_height)
    
    print("\n处理完成!")
    print(f"输出目录: {args.output_dir}")

if __name__ == '__main__':
    # 示例使用方法
    if len(os.sys.argv) == 1:
        print("使用方法:")
        print("python process_zju_crop2.py --images_dir /path/to/images --masks_dir /path/to/masks --camera_file /path/to/cameras.npz --output_dir /path/to/output")
        print("\n参数说明:")
        print("--images_dir: 输入图片目录")
        print("--masks_dir: 输入mask目录（可选）")
        print("--camera_file: 相机参数文件(.npz)")
        print("--output_dir: 输出根目录")
        print("\n操作说明:")
        print("1. 程序会弹出第一张图片")
        print("2. 用鼠标拖拽选择裁剪区域")
        print("3. 按'c'确认选择，'r'重置选择，'q'退出")
    else:
        main()



# --images_dir /home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/386/images --masks_dir /home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/386/masks --camera_file /home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap/386/cameras.npz --output_dir /home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/386_crop
