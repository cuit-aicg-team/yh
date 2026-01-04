import cv2
import os
import json

# 全局变量
rectangles = []  # 存储全局矩形框
current_rect_start = None  # 当前矩形的起始点
img = None  # 当前显示的图像
img_copy = None  # 用于动态显示矩形的临时图像

# 鼠标事件回调函数
def click_and_draw_rectangle(event, x, y, flags, param):
    global current_rect_start, img_copy, rectangles

    if event == cv2.EVENT_LBUTTONDOWN:  # 左键按下，记录起点
        current_rect_start = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and current_rect_start:  # 鼠标移动，实时绘制矩形
        img_copy = img.copy()
        for rect in rectangles:
            cv2.rectangle(img_copy, (rect[0], rect[1]), (rect[2], rect[3]), (0, 0, 255), 2)  # 已完成的矩形
        cv2.rectangle(img_copy, current_rect_start, (x, y), (255, 0, 0), 2)  # 当前矩形
        cv2.imshow("Image", img_copy)

    elif event == cv2.EVENT_LBUTTONUP:  # 左键释放，记录矩形框
        x1, y1 = current_rect_start
        x2, y2 = x, y
        # 确保矩形点的顺序：左上角(x1, y1) 右下角(x2, y2)
        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])
        rectangles.append([x1, y1, x2, y2])  # 添加矩形
        img_copy = img.copy()
        for rect in rectangles:
            cv2.rectangle(img_copy, (rect[0], rect[1]), (rect[2], rect[3]), (0, 0, 255), 2)
        cv2.imshow("Image", img_copy)
        current_rect_start = None  # 重置起点

# 按文件夹读取图片
def load_images_from_folder(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        image_path = os.path.join(folder, filename)
        if os.path.isfile(image_path) and filename.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'tiff')):
            images.append(image_path)
    return images

# 处理图片
def process_images(folder, output_file):
    global img, img_copy, rectangles

    # 获取图片列表
    images = load_images_from_folder(folder)
    if not images:
        print("No images found in the folder.")
        return

    # 创建输出目录
    output_folder = os.path.join(folder, "output")
    os.makedirs(output_folder, exist_ok=True)

    # 只在第一张图片上绘制矩形框
    first_image_path = images[0]
    img = cv2.imread(first_image_path)
    if img is None:
        print(f"Error: Unable to load image {first_image_path}.")
        return

    img_copy = img.copy()
    rectangles = []  # 重置矩形框

    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", click_and_draw_rectangle)

    # 显示第一张图片，允许用户绘制多个矩形框
    while True:
        cv2.imshow("Image", img_copy)
        key = cv2.waitKey(1)

        # 按 'q' 键退出绘制
        if key == ord('q'):
            break

    cv2.destroyWindow("Image")

    if not rectangles:
        print("No rectangles drawn. Exiting...")
        return

    # 对所有图片进行裁剪和保存
    for image_path in images:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Unable to load image {image_path}. Skipping...")
            continue

        img_copy = img.copy()
        for i, rect in enumerate(rectangles):
            x1, y1, x2, y2 = rect
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # 保存裁剪后的图片
            cropped_img = img[y1:y2, x1:x2]
            cropped_img_path = os.path.join(output_folder, f"{os.path.basename(image_path).split('.')[0]}_crop_{i+1}.png")
            cv2.imwrite(cropped_img_path, cropped_img)

        # 保存带矩形框的原图片
        annotated_img_path = os.path.join(output_folder, f"{os.path.basename(image_path).split('.')[0]}_annotated.png")
        cv2.imwrite(annotated_img_path, img_copy)

    # 将矩形框信息保存到 JSON 文件中
    with open(output_file, "w") as f:
        json.dump({"rectangles": rectangles}, f, indent=4)
    print(f"Results saved to {output_file}")

# 示例调用
folder = r"/home/data2/yuanhai/paper_images_data/anim/figure5/female4"  # 图片文件夹路径
output_file = os.path.join(folder, "output", "rectangles.json")

process_images(folder, output_file)
