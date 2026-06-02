import numpy as np
import torch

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
    
    # 计算每个时间步长对应的实际时间宽度
    scale = num_bins / max_time 
    
    # 连续 -> 离散索引
    time_idx = np.floor(time_raw * scale).astype(int)
    
    # 边界处理 (Clamping)
    # 防止时间超过 max_time (比如 61.2个月 -> 索引 61 -> 越界)
    # 超过 max_time 的通常设为 num_bins-1，且必须视作删失(event=0)，
    time_idx = np.clip(time_idx, 0, num_bins - 1)
    
    return torch.LongTensor(time_idx), torch.FloatTensor(event_raw)

# === 使用示例 ===
raw_times = [13.5, 4.2, 59.9, 62.0]
raw_events = [1,   0,   1,    0] # 1=复发, 0=未复发(删失)

y_time, y_event = process_labels(raw_times, raw_events, num_bins=60, max_time=60)

print(f"原始时间: {raw_times}")
print(f"离散索引: {y_time}") 
# 输出期望: [13, 4, 59, 59]