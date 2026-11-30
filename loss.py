import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import os

# ==================== 可复现性设置 ====================
def set_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)



import torch
import torch.nn as nn
import torch.nn.functional as F


class FAConstrainedFocalLoss(nn.Module):
    """
    带虚警软约束与防过拟合正则化的 Focal Loss（单次 Softmax 规范版）
    新增正则项：
      1. label_smoothing : 标签平滑（推荐 0.05），防止训练集杂波 Logit 无限膨胀导致 CFAR 门限泛化变差
      2. logit_l2_weight : Logit L2 正则（推荐 0.0 或 1e-3），直接抑制输出 Logit 模长发散
    """

    def __init__(
        self,
        alpha=0.85,
        gamma=2.0,
        lambda_fa=2.0,
        T0=0.5,
        use_logit_margin=True,
        margin=2.0,
        label_smoothing=0.05,
        logit_l2_weight=0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_fa = lambda_fa
        self.T0 = T0
        self.use_logit_margin = use_logit_margin
        self.margin = margin
        self.label_smoothing = label_smoothing
        self.logit_l2_weight = logit_l2_weight

    def forward(self, logits, target, valid_mask=None):
        """
        logits: [B, 2, S, W] 未经 Softmax 的原始输出
        target: [B, S, W] 标签 (0=杂波, 1=目标, -1=保护单元)
        """
        if valid_mask is None:
            valid_mask = (target >= 0)
        else:
            valid_mask = valid_mask & (target >= 0)

        valid_float = valid_mask.float()
        valid_count = valid_float.sum() + 1e-8

        # 1. 数值稳定的概率与对数概率（单次 log_softmax）
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        target_clean = target.clamp(min=0)
        target_f = target_clean.float()

        # Focal 调制因子仍基于真实硬标签的 pt，确保难易样本聚焦逻辑不变
        pt = torch.where(target_clean == 1, probs[:, 1, ...], probs[:, 0, ...])
        alpha_t = torch.where(target_clean == 1, self.alpha, 1.0 - self.alpha)

        # 加入标准二分类标签平滑（与 PyTorch nn.CrossEntropyLoss(label_smoothing=eps) 公式一致）
        if self.label_smoothing > 0.0:
            eps = self.label_smoothing
            # target=1 -> q1 = 1 - eps/2, q0 = eps/2
            # target=0 -> q1 = eps/2,     q0 = 1 - eps/2
            q1 = target_f * (1.0 - eps) + 0.5 * eps
            q0 = 1.0 - q1
            ce_loss = -(q0 * log_probs[:, 0, ...] + q1 * log_probs[:, 1, ...])
        else:
            log_pt = torch.where(target_clean == 1, log_probs[:, 1, ...], log_probs[:, 0, ...])
            ce_loss = -log_pt

        focal_loss = alpha_t * torch.pow(1.0 - pt, self.gamma) * ce_loss
        focal_loss = (focal_loss * valid_float).sum() / valid_count

        # 2. 平滑可导的虚警软约束（仅作用于杂波单元）
        clutter_mask = (target == 0) & valid_mask
        if clutter_mask.sum() > 0:
            if self.use_logit_margin:
                logit_diff = logits[:, 0, ...] - logits[:, 1, ...]
                soft_penalty = F.relu(self.margin - logit_diff) ** 2
            else:
                p_t = probs[:, 1, ...]
                soft_penalty = F.relu(p_t - self.T0) ** 2

            fa_penalty_val = (soft_penalty * clutter_mask.float()).sum() / (clutter_mask.sum() + 1e-8)
            fa_loss = self.lambda_fa * fa_penalty_val
        else:
            fa_loss = torch.tensor(0.0, device=logits.device)

        # 3. 可选：轻量 Logit L2 正则（直接约束输出幅值不发散）
        if self.logit_l2_weight > 0.0:
            logit_l2 = (logits ** 2).mean(dim=1)  # [B, S, W]
            l2_loss = self.logit_l2_weight * ((logit_l2 * valid_float).sum() / valid_count)
        else:
            l2_loss = torch.tensor(0.0, device=logits.device)

        return focal_loss + fa_loss + l2_loss
