import cv2
import numpy as np
import os

def extract_connected_tissue_slices(
    img_path,
    output_dir="connected_tissue_slices",
    min_area=5000,  # 组织区域最小面积（过滤小噪声）
    jpg_quality=95,
    # 形态学参数（控制间断区域的连接程度）
    dilate_kernel_size=(15, 15),  # 膨胀核大小（越大越易连接间断）
    dilate_iterations=3,          # 膨胀次数（越多越易连接间断）
    erode_iterations=1            # 腐蚀次数（修复膨胀后的边界）
):
    """
    提取存在间断的组织区域（将间断部分合并为单个切片）
    """
    # 1. 读取大尺寸图像（OpenCV原生支持大JPG）
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像：{img_path}")
    img_height, img_width = img.shape[:2]
    print(f"原图像尺寸：{img_height}×{img_width}")

    # 2. HSV颜色分割：提取粉红色组织区域
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 粉红色HSV范围（可根据图像微调）
    lower_pink = np.array([130, 30, 30])   # 降低饱和度/亮度下限，覆盖浅粉红色
    upper_pink = np.array([179, 255, 255])
    mask = cv2.inRange(hsv, lower_pink, upper_pink)  # 组织区域掩码（白色=组织，黑色=背景）

    # 3. 形态学操作：连接间断的组织
    kernel = np.ones(dilate_kernel_size, np.uint8)
    # 先膨胀：填充间断空隙，合并分散的组织像素
    mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)
    # 再腐蚀：修复膨胀导致的组织边界“模糊”，保留原始形状
    mask = cv2.erode(mask, kernel, iterations=erode_iterations)

    # 4. 连通区域分析：识别合并后的组织区域
    # 返回值：区域数量、区域标签图、区域统计信息、区域中心
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # connectivity=8：8邻域连通（更易合并垂直/水平间断）

    # 5. 筛选有效组织区域（跳过背景区域，面积≥min_area）
    valid_regions = []
    for label in range(1, num_labels):  # 标签0是背景，跳过
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area:
            valid_regions.append(label)
    print(f"检测到合并后的组织区域数量：{len(valid_regions)}")

    # 6. 创建保存目录
    os.makedirs(output_dir, exist_ok=True)

    # 7. 裁剪并保存每个组织区域
    for idx, label in enumerate(valid_regions):
        # 获取区域的边界框（x:左, y:上, w:宽, h:高）
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        
        # 确保边界框不超出图像范围
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_width - x)
        h = min(h, img_height - y)
        
        # 裁剪组织区域
        tissue_slice = img[y:y+h, x:x+w]
        # 保存为JPG
        save_path = os.path.join(output_dir, f"tissue_slice_{idx+1}.jpg")
        cv2.imwrite(save_path, tissue_slice, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
        print(f"已保存：{save_path}（尺寸：{h}×{w}）")

    return f"提取完成，共{len(valid_regions)}个组织切片，保存至：{output_dir}"


# ---------------------- 运行示例 ----------------------
if __name__ == "__main__":
    large_img_path = "output.jpg"
    result = extract_connected_tissue_slices(
        img_path=large_img_path,
        min_area=500000,          # 若组织较小，可减小为2000
        dilate_kernel_size=(120, 120),  # 组织间断越大，核尺寸越大
        dilate_iterations=3     
    )
    print(result)