# import nibabel as nib
# import numpy as np
# import matplotlib.pyplot as plt

# img_p = "/home/nfs05/yanght/survpca/MONAI/data/MRI/example/4_t2_fse_tra_3mm.nii.gz"
# seg_p = "/home/nfs05/yanght/survpca/MONAI/bundles/prostate_mri_anatomy/eval/4_t2_fse_tra_3mm/4_t2_fse_tra_3mm_trans.nii.gz"

# img = nib.load(img_p); seg = nib.load(seg_p)
# I = img.get_fdata().astype(np.float32)
# M = (seg.get_fdata() > 0.5).astype(np.uint8)

# print("shapes:", I.shape, M.shape)
# print("voxel size:", img.header.get_zooms()[:3])

# # 选一个有前列腺的切片：找掩膜在 z 轴上体素最多的层
# z = np.argmax(M.sum(axis=(0,1)))

# sl_img = I[:,:,z]
# sl_msk = M[:,:,z]

# # 归一化显示
# vmin, vmax = np.percentile(sl_img, [0.5, 99.5])
# sl_img = np.clip((sl_img - vmin) / (vmax - vmin + 1e-6), 0, 1)

# plt.figure(figsize=(10,4))
# plt.subplot(1,2,1); plt.title("image")
# plt.imshow(sl_img, cmap="gray"); plt.axis("off")

# plt.subplot(1,2,2); plt.title("image + mask")
# plt.imshow(sl_img, cmap="gray"); 
# plt.imshow(np.ma.masked_where(sl_msk==0, sl_msk), alpha=0.35)  # 叠掩膜
# plt.axis("off")
# plt.tight_layout(); plt.show()

# import pyvips
# img = pyvips.Image.new_from_file('/home/nfs05/yanght/survpca/MUSK/3_slides_example.svs', access='sequential')
# # img.write_to_file('output.webp', Q=90)
# max_dim = 65500
# scale = min(max_dim / img.width, max_dim / img.height)
# if scale < 1:
#     img = img.resize(scale)  # 按比例缩小

# # 保存为JPEG（此时尺寸符合限制）
# img.write_to_file('output.jpg[Q=90]')

from monai.data import WSIDataset
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd
from PIL import Image
import numpy as np

# 1. 定义WSI分块加载管道
transform = Compose([
    LoadImaged(keys="image", level=0, tile_size=(1024, 1024), offset=(0, 0)),  # 分块大小1024×1024
    EnsureChannelFirstd(keys="image"),
    ScaleIntensityd(keys="image", minv=0.0, maxv=255.0),
])

# 2. 加载WSI数据集
dataset = WSIDataset(
    data=[{"image": "/home/nfs05/yanght/survpca/MUSK/3_slides_example.svs"}],
    transform=transform,
    level=0,  # 高分辨率层级
    tile_size=(1024, 1024),  # 分块尺寸
    offset=(0, 0),  # 起始偏移
    max_tiles=10,  # 仅处理前10个块（可选）
)

# 3. 遍历块并保存为JPG
for idx, data in enumerate(dataset):
    tile = data["image"].squeeze(0).cpu().numpy()  # [H, W, C]（若为RGB）或[H, W]
    if tile.ndim == 2:  # 单通道转RGB
        pil_tile = Image.fromarray(tile.astype(np.uint8), mode="L").convert("RGB")
    else:
        pil_tile = Image.fromarray(tile.astype(np.uint8))
    pil_tile.save(f"./wsi/wsi_tile_{idx}.jpg", quality=90)