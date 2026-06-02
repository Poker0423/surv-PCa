import torch
import torch.nn as nn
import torch.nn.functional as F


# MSI 模态专用编码器 (3D CNN)
class MSI3DEncoder(nn.Module):
    """
    处理 3D 医学影像数据 (Batch, 3, 128, 128, 128)
    将其压缩为一个特征向量
    """
    def __init__(self, out_dim=256):
        super().__init__()
        # 一个简单的 4层 3D CNN 结构
        self.net = nn.Sequential(
            # Block 1: Input (3, 128, 128, 128) -> (16, 64, 64, 64)
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),

            # Block 2: -> (32, 32, 32, 32)
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),

            # Block 3: -> (64, 16, 16, 16)
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
            
            # Block 4: -> (128, 8, 8, 8)
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(2),
        )
        # Global Average Pooling: (128, 8, 8, 8) -> (128, 1, 1, 1) -> (128)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        # x: (Batch, 3, 128, 128, 128)
        feat = self.net(x)
        feat = self.gap(feat).view(feat.size(0), -1)
        return self.fc(feat)

# 可拓展的多模态 DeepHit 模型 (Transformer Fusion)

class ScalableDeepHit(nn.Module):
    def __init__(self, text_dim=768, path_dim=2048, hidden_dim=256, num_durations=60):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # --- A. 模态适配器 (Adapters) ---
        # 将不同维度的输入投影到统一的 hidden_dim
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.path_proj = nn.Linear(path_dim, hidden_dim)
        self.msi_encoder = MSI3DEncoder(out_dim=hidden_dim)
        
        # --- B. 模态类型 Embedding (可选，增强模型对模态类型的感知) ---
        # 0: Text, 1: Path, 2: MSI
        self.modality_type_emb = nn.Embedding(3, hidden_dim)

        # --- C. 全局风险 Token (CLS Token) ---
        # 类似 BERT 的 [CLS]，用于聚合所有模态的信息进行最终预测
        self.risk_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

        # --- D. 融合层 (Transformer Encoder) ---
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.fusion_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # --- E. DeepHit 预测头 ---
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_durations) # 输出 PMF
        )

    def forward(self, text=None, pathology=None, msi=None):
        """
        支持任意模态组合输入。
        如果某个模态缺失，传入 None 即可。
        """
        batch_size = 0
        tokens_list = []

        # 1. 构建 Risk Token (Batch, 1, Dim)
        # 自动推断 Batch Size
        if text is not None: batch_size = text.size(0)
        elif pathology is not None: batch_size = pathology.size(0)
        elif msi is not None: batch_size = msi.size(0)
        else: raise ValueError("至少需要输入一种模态")
        
        # 复制 Risk Token 到当前 Batch 大小
        cls_tokens = self.risk_token.expand(batch_size, -1, -1)
        tokens_list.append(cls_tokens)

        # 2. 处理各模态输入
        if text is not None:
            # Text Processing
            t_emb = self.text_proj(text).unsqueeze(1) # (B, 1, Dim)
            t_emb = t_emb + self.modality_type_emb(torch.tensor(0, device=text.device))
            tokens_list.append(t_emb)
            
        if pathology is not None:
            # Pathology Processing (处理可能的 (B, 1, 2048) 或 (B, 2048))
            if pathology.dim() == 2: pathology = pathology.unsqueeze(1)
            p_emb = self.path_proj(pathology) # (B, 1, Dim)
            p_emb = p_emb + self.modality_type_emb(torch.tensor(1, device=pathology.device))
            tokens_list.append(p_emb)
            
        if msi is not None:
            # MSI Processing
            m_emb = self.msi_encoder(msi).unsqueeze(1) # (B, 1, Dim)
            m_emb = m_emb + self.modality_type_emb(torch.tensor(2, device=msi.device))
            tokens_list.append(m_emb)

        # 3. 拼接序列
        # 形状变为 (Batch, Seq_Len, Dim)，其中 Seq_Len 根据输入模态数量动态变化 (2, 3, 或 4)
        x = torch.cat(tokens_list, dim=1)

        # 4. Transformer 融合
        # Transformer 可以处理变长序列，只要同一 Batch 内序列长度一致
        # (如果同一 Batch 内样本模态缺失情况不一致，需要加 padding_mask，这里假设同一 Batch 配置相同)
        fused_x = self.fusion_encoder(x)

        # 5. 取出 [CLS] Token 进行预测
        # 索引 0 对应 risk_token
        final_feat = fused_x[:, 0, :] 
        
        logits = self.head(final_feat)
        return F.softmax(logits, dim=1)

# ── H2 消融：拼接融合 ────────────────────────────────────────────────────────────
class ConcatFusionDeepHit(nn.Module):
    """H2 基线：早期拼接融合。text_proj + path_proj → concat → Linear → DeepHit。"""
    def __init__(self, text_dim=768, path_dim=2048, hidden_dim=256, num_durations=60):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.path_proj = nn.Linear(path_dim, hidden_dim)
        self.modality_type_emb = nn.Embedding(2, hidden_dim)
        # 两路拼接后接 MLP；单模态时第二路补零，保持同尺寸
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_durations),
        )

    def forward(self, text=None, pathology=None, msi=None):
        dev = (text if text is not None else pathology).device
        if text is not None:
            t = self.text_proj(text) + self.modality_type_emb(
                torch.zeros(1, dtype=torch.long, device=dev))
        else:
            b = pathology.shape[0] if pathology is not None else 1
            t = torch.zeros(b, self.text_proj.out_features, device=dev)

        if pathology is not None:
            if pathology.dim() == 3:
                pathology = pathology.squeeze(1)
            p = self.path_proj(pathology) + self.modality_type_emb(
                torch.ones(1, dtype=torch.long, device=dev))
        else:
            b = text.shape[0] if text is not None else 1
            p = torch.zeros(b, self.path_proj.out_features, device=dev)

        fused = torch.cat([t, p], dim=-1)
        return F.softmax(self.head(fused), dim=1)


# ── H2 消融：标量注意力融合 ───────────────────────────────────────────────────────
class SimpleAttentionFusionDeepHit(nn.Module):
    """H2：ABMIL 风格的标量注意力加权融合。"""
    def __init__(self, text_dim=768, path_dim=2048, hidden_dim=256, num_durations=60):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.path_proj = nn.Linear(path_dim, hidden_dim)
        self.modality_type_emb = nn.Embedding(2, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_durations),
        )

    def forward(self, text=None, pathology=None, msi=None):
        dev = (text if text is not None else pathology).device
        tokens = []
        if text is not None:
            tokens.append(self.text_proj(text) +
                          self.modality_type_emb(torch.zeros(1, dtype=torch.long, device=dev)))
        if pathology is not None:
            if pathology.dim() == 3:
                pathology = pathology.squeeze(1)
            tokens.append(self.path_proj(pathology) +
                          self.modality_type_emb(torch.ones(1, dtype=torch.long, device=dev)))
        if len(tokens) == 0:
            raise ValueError("至少需要一种模态")

        stacked = torch.stack(tokens, dim=1)           # (B, N, D)
        scores  = self.attn_w(stacked).squeeze(-1)     # (B, N)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        fused   = (weights * stacked).sum(1)           # (B, D)
        return F.softmax(self.head(fused), dim=1)


# ── H2 消融：张量融合网络（低秩近似）────────────────────────────────────────────────
class TFNDeepHit(nn.Module):
    """H2：Tensor Fusion Network（低秩外积融合，tfn_rank=32 控制计算量）。"""
    def __init__(self, text_dim=768, path_dim=2048, hidden_dim=256,
                 tfn_rank=32, num_durations=60):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, tfn_rank)
        self.path_proj = nn.Linear(path_dim, tfn_rank)
        # 拼接 bias 单元后外积 → (rank+1)^2 维
        tfn_out = (tfn_rank + 1) ** 2
        self.fusion_fc   = nn.Linear(tfn_out, hidden_dim)
        self._single_fc  = nn.Linear(tfn_rank + 1, hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_durations),
        )

    def forward(self, text=None, pathology=None, msi=None):
        dev   = (text if text is not None else pathology).device
        ones  = None
        t_bias, p_bias = None, None

        if text is not None:
            t = F.relu(self.text_proj(text))
            ones = torch.ones(t.shape[0], 1, device=dev)
            t_bias = torch.cat([t, ones], dim=-1)

        if pathology is not None:
            if pathology.dim() == 3:
                pathology = pathology.squeeze(1)
            p = F.relu(self.path_proj(pathology))
            if ones is None:
                ones = torch.ones(p.shape[0], 1, device=dev)
            p_bias = torch.cat([p, ones], dim=-1)

        if t_bias is not None and p_bias is not None:
            outer = torch.bmm(t_bias.unsqueeze(2), p_bias.unsqueeze(1))
            fused = self.fusion_fc(outer.flatten(1))
        elif t_bias is not None:
            fused = self._single_fc(t_bias)
        else:
            fused = self._single_fc(p_bias)

        return F.softmax(self.head(fused), dim=1)


class DeepHitNLLLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, y_pred, y_time, y_event):
        """
        y_pred: (Batch, num_bins) -> 经过 Softmax 的概率分布
        y_time: (Batch,) -> 离散后的时间索引 (例如 13)
        y_event: (Batch,) -> 1=复发, 0=删失
        """
        # 防止 log(0)
        epsilon = 1e-7 
        y_pred = torch.clamp(y_pred, epsilon, 1.0 - epsilon)
        
        # 1. 创建 Mask 来提取特定时间点的概率
        # one_hot: (Batch, num_bins) 全0，只有对应时间点为1
        # 例如 y_time=13，则第13位是1
        mask = torch.zeros_like(y_pred)
        mask.scatter_(1, y_time.unsqueeze(1), 1.)
        
        # === Case A: Uncensored (Event = 1) ===
        # 直接获取预测在该时间点发生的概率 P(T=t)
        # 也就是 y_pred 中 index 为 13 的那个值
        prob_density = torch.sum(mask * y_pred, dim=1)
        
        # === Case B: Censored (Event = 0) ===
        # 获取生存概率 S(T > t)
        # DeepHit 输出的是 PMF，累加得到 CDF，生存函数 S = 1 - CDF
        # 这里需要注意：如果是离散时间，S(t) 通常指 t 时刻之后存活的概率
        
        # 计算 CDF (Cumulative Density Function)
        cdf = torch.cumsum(y_pred, dim=1)
        
        # 获取 t 时刻的 CDF 值
        cdf_at_time = torch.sum(mask * cdf, dim=1)
        
        # 生存概率 = 1 - t时刻的累积概率
        survival_prob = 1.0 - cdf_at_time
        
        # === 组合 Loss ===
        # Log-Likelihood:
        # 如果 E=1, loss = -log(P(T=t))
        # 如果 E=0, loss = -log(S(T>t))
        
        loss_uncensored = -torch.log(prob_density) * y_event
        loss_censored   = -torch.log(survival_prob) * (1.0 - y_event)
        
        total_loss = torch.mean(loss_uncensored + loss_censored)
        return total_loss
    