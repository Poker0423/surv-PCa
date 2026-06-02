import openslide
from PIL import Image
import os

def svs_to_jpg(
    svs_path,
    output_jpg_path,
    max_size=2000,  # 缩放后图像的最大边长（保持比例）
    jpg_quality=95  # JPG保存质量（0-100）
):
    """
    将SVS格式病理图像转为JPG（自动缩放避免内存溢出）
    """
    # 1. 检查SVS文件是否存在
    if not os.path.exists(svs_path):
        raise FileNotFoundError(f"SVS文件不存在：{svs_path}")

    # 2. 用OpenSlide打开SVS
    try:
        slide = openslide.OpenSlide(svs_path)
        print(f"SVS原始尺寸：{slide.dimensions}（宽×高）")
    except Exception as e:
        raise RuntimeError(f"打开SVS失败：{str(e)}")

    # 3. 计算缩放比例（保持宽高比）
    width, height = slide.dimensions
    scale = max_size / max(width, height)  # 缩放到最大边长≤max_size
    new_width = int(width * scale)
    new_height = int(height * scale)
    print(f"缩放后尺寸：{new_width}×{new_height}")

    # 4. 获取缩放后的图像（用OpenSlide的get_thumbnail，高效无内存溢出）
    thumbnail = slide.get_thumbnail((new_width, new_height))

    # 5. 转为RGB格式（避免RGBA转JPG出错）
    if thumbnail.mode == "RGBA":
        thumbnail = thumbnail.convert("RGB")

    # 6. 保存为JPG
    thumbnail.save(output_jpg_path, "JPEG", quality=jpg_quality)
    print(f"已保存JPG：{output_jpg_path}")

    # 7. 关闭SVS
    slide.close()
    return output_jpg_path


# ---------------------- 运行示例 ----------------------
if __name__ == "__main__":
    # 替换为你的SVS路径和输出JPG路径
    input_svs = "MUSK/3_slides_example.svs"
    output_jpg = "./svsjpg/output_image.jpg"
    
    # 执行转换
    svs_to_jpg(
        svs_path=input_svs,
        output_jpg_path=output_jpg,
        max_size=18784,  # 若需更大尺寸，可改为4000（注意内存）
        jpg_quality=95
    )