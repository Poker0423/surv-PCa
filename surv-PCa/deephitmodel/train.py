import torch
from multimodel import ScalableDeepHit,DeepHitNLLLoss
import numpy as np

def process_labels(time_raw, event_raw, num_bins=60, max_time=60.0):
    """
    将连续时间和事件状态转换为 DeepHit 训练所需的格式。
    
    参数:
    time_raw: list or np.array, 原始时间 (如 [13.5, 5.2, ...])
    event_raw: list or np.array, 事件状态 (1=复发, 0=删失)
    num_bins: int, 模型输出层的大小 (如 60)
    max_time: float, 关注的最大时间范围 (如 60.0 个月)
    
    返回:
    time_idx_tensor: LongTensor, 离散化后的时间索引 (0 到 num_bins-1)
    event_tensor: FloatTensor, 事件指示器
    """
    time_raw = np.array(time_raw)
    event_raw = np.array(event_raw)
    
    # 1. 归一化并离散化
    # 计算每个时间步长对应的实际时间宽度
    # 如果 max_time=60, num_bins=60, 则 scale=1.0
    scale = num_bins / max_time 
    
    # 核心步骤：连续 -> 离散索引
    # 13.5 * (60/60) = 13.5 -> floor -> 13
    time_idx = np.floor(time_raw * scale).astype(int)
    
    # 2. 边界处理 (Clamping)
    # 防止时间超过 max_time (比如 61.2个月 -> 索引 61 -> 越界)
    # 超过 max_time 的通常设为 num_bins-1，且必须视作删失(event=0)，
    # 除非你确定最后时刻发生了事件。这里简单处理为截断。
    time_idx = np.clip(time_idx, 0, num_bins - 1)
    
    return torch.LongTensor(time_idx), torch.FloatTensor(event_raw)

# === 使用示例 ===
raw_times = [13.5, 4.2, 59.9, 62.0]
raw_events = [1,   0,   1,    0] # 1=复发, 0=未复发(删失)

y_time, y_event = process_labels(raw_times, raw_events, num_bins=60, max_time=60)

print(f"原始时间: {raw_times}")
print(f"离散索引: {y_time}") 
# 输出期望: [13, 4, 59, 59]

# 初始化
num_bins = 60
model = ScalableDeepHit(num_durations=num_bins).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = DeepHitNLLLoss()

# 模拟一个 Batch 的原始数据
# 假设 batch_size = 2
raw_text = torch.randn(2, 768).cuda()
raw_msi  = torch.randn(2, 3, 128, 128, 128).cuda() # MSI数据

# 标签：患者A 13.5月复发(1)，患者B 20.1月删失(0)
target_times_raw = [13.5, 20.1]
target_events_raw = [1, 0]

# --- 训练步骤 ---

# 1. 标签预处理 (在 Dataset/Dataloader 中做最好，这里演示用)
y_time_idx, y_event = process_labels(
    target_times_raw, 
    target_events_raw, 
    num_bins=60, 
    max_time=60.0
)
y_time_idx = y_time_idx.cuda()
y_event = y_event.cuda()

# 2. Forward
optimizer.zero_grad()
# 假设只用 text + msi
preds = model(text=raw_text, msi=raw_msi) # 输出 (Batch, 60) 的概率分布

# 3. 计算 Loss
# 模型会尝试让 Sample A 在 index 13 的概率最高
# 模型会尝试让 Sample B 在 index 20 之后的概率总和最高
loss = loss_fn(preds, y_time_idx, y_event)

# 4. Backward
loss.backward()
optimizer.step()

print(f"Loss: {loss.item():.4f}")