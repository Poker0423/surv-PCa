# import dicom2nifti
 
# # 转换整个DICOM目录到单个NIFTI文件，并自动重定向
# dicom2nifti.convert_directory('./MONAI/data/MRI/T2_FSE_TRA_3mm', './MONAI/data/MRI', compression=True, reorient=True)

# import torch
# from timm.models import create_model
# from musk import utils, modeling
# from PIL import Image
# from transformers import XLMRobertaTokenizer
# from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
# import torchvision
# # from huggingface_hub import login
# # login(<HF Token>)
# device = torch.device("cuda")

# model_config = "musk_large_patch16_384"
# model = create_model(model_config).eval()
# # print(model)
# utils.load_model_and_may_interpolate("/home/nfs05/yanght/survpca/MUSK/musk/models/musk_model/model.safetensors", model, 'model|module', '')
# model.to(device, dtype=torch.float16)
# model.eval()
# # <<<<<<<<<<<< load model <<<<<<<<<<<< #

# # >>>>>>>>>>>> process image >>>>>>>>>>> #
# # load an image and process it
# img_size = 384
# transform = torchvision.transforms.Compose([
#     torchvision.transforms.Resize(img_size, interpolation=3, antialias=True),
#     torchvision.transforms.CenterCrop((img_size, img_size)),
#     torchvision.transforms.ToTensor(),
#     torchvision.transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD)
# ])

# img = Image.open('/home/nfs05/yanght/survpca/MUSK/assets/lungaca1014.jpeg').convert("RGB")  # input image
# img_tensor = transform(img).unsqueeze(0)
# with torch.inference_mode():
#     image_embeddings = model(
#         image=img_tensor.to(device, dtype=torch.float16),
#         with_head=False, # We only use the retrieval head for image-text retrieval tasks.
#         out_norm=True,
#         ms_aug=True  # by default it is False, `image_embeddings` will be 1024-dim; if True, it will be 2048-dim.
#         )[0]  # return (vision_cls, text_cls)

# print(image_embeddings.shape)
import cv2
import numpy as np
import os

def extract_tissue_parts(image_path, output_dir="extracted_parts", min_area_threshold=5000, padding=10):
    """
    从病理切片大图中提取单独的组织部分。

    Args:
        image_path (str): 原始大图的路径.
        output_dir (str): 保存提取小图的文件夹路径.
        min_area_threshold (int): 最小面积阈值. 小于此像素面积的轮廓将被视为噪点忽略.
                                  根据你的实际大图分辨率，可能需要调整此值.
        padding (int): 裁剪时在边界周围增加的像素填充量，让结果更好看.
    """

    # 1. 检查并创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 2. 读取图像
    # 提示：对于非常巨大的图像，如果内存不足，可能需要使用专门的库如 pyvips，
    # 但标准 OpenCV 对于一般的大图（如几千乘几千像素）通常没问题。
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误: 无法读取图像: {image_path}")
        return

    print(f"成功载入图像，尺寸: {img.shape}")
    original_img = img.copy() # 保留一份原始彩色图像用于裁剪

    # 3. 预处理
    # 转为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. 阈值化 (Thresholding)
    # 使用 Otsu's 方法自动寻找最佳阈值，并使用 THRESH_BINARY_INV 进行反向
    # 反向的原因是：背景是浅色(高像素值)，前景是深色(低像素值)。
    # 我们希望前景变成白色(255)，背景变成黑色(0)。
    ret, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # (可选调试) 显示中间结果，按任意键继续
    # cv2.imshow("Threshold", cv2.resize(thresh, (0,0), fx=0.3, fy=0.3))
    # cv2.waitKey(0)

    # 5. 形态学操作 (Morphological Operations)
    # 使用“闭运算”(Closing)来填充组织内部可能存在的小孔洞，使轮廓更完整
    kernel = np.ones((15, 15), np.uint8) # 卷积核大小根据实际情况调整
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 6. 查找轮廓 (Find Contours)
    # RETR_EXTERNAL 只查找最外层轮廓
    contours, hierarchy = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"初步检测到 {len(contours)} 个轮廓区域。")

    count = 0
    # 7. 遍历轮廓并裁剪
    for i, cnt in enumerate(contours):
        # 计算轮廓面积
        area = cv2.contourArea(cnt)

        # 过滤掉太小的噪点
        if area < min_area_threshold:
            continue

        # 获取外接矩形坐标 (x, y, width, height)
        x, y, w, h = cv2.boundingRect(cnt)

        # 添加填充 (Padding) 并确保不超出图像边界
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img.shape[1], x + w + padding)
        y2 = min(img.shape[0], y + h + padding)

        # 在原始彩色图像上进行裁剪
        roi = original_img[y1:y2, x1:x2]

        # 构建输出文件名
        output_filename = os.path.join(output_dir, f"tissue_part_{count + 1}.jpg")

        # 保存裁剪后的图像
        cv2.imwrite(output_filename, roi)
        print(f"已保存: {output_filename} (面积: {int(area)}, 位置: x={x}, y={y}, w={w}, h={h})")
        count += 1

    print(f"处理完成！共提取了 {count} 个有效组织部分。保存在 '{output_dir}' 目录下。")
    # cv2.destroyAllWindows() # 使用 imshow，需要加上这句

if __name__ == "__main__":

    input_image = "output.jpg" 

    MIN_AREA = 100000 
    
    # 运行提取函数
    extract_tissue_parts(input_image, output_dir="output_tissues", min_area_threshold=MIN_AREA, padding=20)
