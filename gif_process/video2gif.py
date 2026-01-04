from moviepy.editor import VideoFileClip
import imageio
import numpy as np


def video_to_gif(
        input_path: str,
        output_path: str,
        duration_seconds: float = 5.0,
        fps: int = 30,
        target_size: tuple = (1080, 1080),
        quality: int = 100
):
    """
    全能视频转GIF工具
    :param input_path: 输入视频路径
    :param output_path: 输出GIF路径
    :param duration_seconds: GIF时长（秒）
    :param fps: 帧率（每秒帧数）
    :param target_size: 输出尺寸（宽，高）
    :param quality: 颜色质量（1-100）
    """
    with VideoFileClip(input_path) as clip:
        # 智能尺寸适配
        target_width, target_height = target_size
        aspect_ratio = clip.w / clip.h

        # 自动方向检测
        if aspect_ratio >= 1:  # 横屏或方屏
            scaled_clip = clip.resize(height=target_height)
            crop_width = min(scaled_clip.w, target_width)
            processed_clip = scaled_clip.crop(
                x_center=scaled_clip.w / 2,
                y_center=scaled_clip.h / 2,
                width=crop_width,
                height=target_height
            )
        else:  # 竖屏
            scaled_clip = clip.resize(width=target_width)
            crop_height = min(scaled_clip.h, target_height)
            processed_clip = scaled_clip.crop(
                x_center=scaled_clip.w / 2,
                y_center=scaled_clip.h / 2,
                width=target_width,
                height=crop_height
            )

        # 时间轴采样算法
        total_frames = int(duration_seconds * fps)
        timestamps = np.linspace(0, processed_clip.duration, total_frames, endpoint=False)

        # 批量获取帧数据
        frames = [processed_clip.get_frame(t) for t in timestamps]

    # 颜色优化配置
    palettesize = 256 if quality >= 50 else 128
    quantizer = 0 if quality >= 80 else 1

    # 计算实际帧持续时间（精确到毫秒）
    frame_duration = 1000 / fps  # 毫秒/帧

    # 写入GIF文件
    with imageio.get_writer(
            output_path,
            mode="I",
            duration=frame_duration,
            palettesize=palettesize,
            quantizer=quantizer,
            loop=0
    ) as writer:
        writer.append_data(np.array(frames))


# 示例调用（生成7秒、24fps、1080x1080的GIF）
video_to_gif(
    input_path="/home/data2/yuanhai/myprogram/OurTools/data/video_data/29.mp4",
    output_path="result/gif_process/29.gif_process",
    duration_seconds=15,
    fps=30,
    target_size=(1920, 1080),
    quality=80
)