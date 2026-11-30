import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 可复现性设置 ====================
def set_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"随机种子已设置为: {seed}")


def split_real_imag(x):
    """分离复数张量的实部和虚部: [B, 2*C, H, W] -> [B, C, H, W], [B, C, H, W]"""
    c = x.shape[1] // 2
    return x[:, :c], x[:, c:]


def merge_real_imag(r, i):
    """合并实部和虚部: [B, 2*C, H, W]"""
    return torch.cat([r, i], dim=1)


def complex_concat(x1, x2):
    """
    正确拼接两个复数张量
    输入: x1, x2 都是 [B, 2*C, H, W] 的复数张量
    输出: [B, 4*C, H, W] 的复数张量，结构为 [实部1|实部2|虚部1|虚部2]
    """
    real1, imag1 = split_real_imag(x1)
    real2, imag2 = split_real_imag(x2)

    real_cat = torch.cat([real1, real2], dim=1)
    imag_cat = torch.cat([imag1, imag2], dim=1)

    return merge_real_imag(real_cat, imag_cat)


class ComplexConv2d(nn.Module):
    """复值卷积层：分离实部/虚部分别卷积，按复数乘法规则合并"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, **kw):
        super().__init__()
        self.real = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, **kw)
        self.imag = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, **kw)

    def forward(self, x):
        real, imag = split_real_imag(x)
        real_o = self.real(real) - self.imag(imag)
        imag_o = self.real(imag) + self.imag(real)
        return merge_real_imag(real_o, imag_o)


class ComplexBatchNorm(nn.Module):
    """复值批归一化：对合并后的实部+虚部通道归一化"""
    def __init__(self, num_features):
        super().__init__()
        self.bn = nn.BatchNorm2d(2 * num_features)

    def forward(self, x):
        assert x.dim() == 4, f"输入维度异常: {x.shape}"
        return self.bn(x)


class CReLU(nn.Module):
    """复值ReLU：实部和虚部分别激活"""
    def forward(self, x):
        real, imag = split_real_imag(x)
        return merge_real_imag(F.relu(real), F.relu(imag))


# 转置维度相关的分割/合并函数（用于序列特征提取）
def split_real_imag_transposed(x):
    """分离转置后的数据（第2维为实部+虚部）"""
    c = x.shape[2] // 2
    return x[:, :, :c, :], x[:, :, c:, :]


def merge_real_imag_transposed(r, i):
    """合并转置后的实部和虚部"""
    return torch.cat([r, i], dim=2)


class ComplexConv2dHChannel(nn.Module):
    """针对H维度的复值卷积：将H作为通道维度精炼"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, **kw):
        super().__init__()
        self.real_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, **kw)
        self.imag_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, **kw)

    def forward(self, x):
        real, imag = split_real_imag_transposed(x)
        real_o = self.real_conv(real) - self.imag_conv(imag)
        imag_o = self.real_conv(imag) + self.imag_conv(real)
        return merge_real_imag_transposed(real_o, imag_o)


class ComplexBatchNormTransposed(nn.Module):
    """转置后的复值批归一化"""
    def __init__(self, num_features):
        super().__init__()
        self.bn_real = nn.BatchNorm2d(num_features)
        self.bn_imag = nn.BatchNorm2d(num_features)

    def forward(self, x):
        real, imag = split_real_imag_transposed(x)
        real_norm = self.bn_real(real)
        imag_norm = self.bn_imag(imag)
        return merge_real_imag_transposed(real_norm, imag_norm)


class CReLUTransposed(nn.Module):
    """转置后的复值ReLU激活"""
    def forward(self, x):
        real, imag = split_real_imag_transposed(x)
        return merge_real_imag_transposed(F.relu(real), F.relu(imag))


class FeatureExtractionModule(nn.Module):
    """特征提取模块：仅确保W维度不变，H维度随卷积自然变化"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            ComplexConv2d(in_channels, out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            ComplexBatchNorm(out_channels),
            CReLU(),
            ComplexConv2d(out_channels, out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            ComplexBatchNorm(out_channels),
            CReLU()
        )

    def forward(self, x):
        return self.conv(x)


class SequenceFeatureExtractionModule(nn.Module):
    """序列特征模块：保留原始H维度下采样（步长(2,1)），仅确保W维度不变"""
    def __init__(self, C1, input_H):
        super().__init__()
        self.local = nn.Sequential(
            ComplexConv2d(C1, 2 * C1, (3, 1), stride=(2, 1), padding=(1, 0)),  # H -> H/2，W不变
            ComplexBatchNorm(2 * C1),
            CReLU(),
            ComplexConv2d(2 * C1, C1, (3, 1), stride=(2, 1), padding=(1, 0)),  # H/2 -> H/4，W不变
            ComplexBatchNorm(C1),
            CReLU()
        )

        self.H_reduced = input_H // 4
        self.mid_c = self.H_reduced // 2
        self.out_c = C1

        self.global_conv = nn.Sequential(
            ComplexConv2dHChannel(self.H_reduced, self.mid_c, kernel_size=1),
            ComplexBatchNormTransposed(self.mid_c),
            CReLUTransposed(),
            ComplexConv2dHChannel(self.mid_c, self.out_c, kernel_size=1),
            ComplexBatchNormTransposed(self.out_c),
            CReLUTransposed()
        )

    def forward(self, x):
        x = self.local(x)
        x = x.permute(0, 2, 1, 3)
        x = self.global_conv(x)
        return x.permute(0, 2, 1, 3)


# ===================== 跨域注意力融合模块 =====================
class CrossDomainAttentionFusion(nn.Module):
    """
    双注意力融合机制（加入全局统计BN以解锁 Sigmoid [0.0, 1.0] 全区间）
    输入: 距离-脉冲域特征(RT) 和 距离-多普勒域特征(RD)
    输出: 融合后的特征
    """
    def __init__(self, C1, reduction_ratio=4):
        super().__init__()
        self.C1 = C1

        # 1. 单域注意力分支组件
        self.single_att_range = ComplexConv2d(C1, C1, kernel_size=1)
        self.single_att_doppler = ComplexConv2d(C1, C1, kernel_size=1)

        self.bn_att_range = nn.BatchNorm2d(C1, momentum=0.01, track_running_stats=True)
        self.bn_att_doppler = nn.BatchNorm2d(C1, momentum=0.01, track_running_stats=True)

        # 2. 跨域注意力分支组件
        self.cross_att = nn.Sequential(
            ComplexConv2d(2 * C1, C1 // reduction_ratio, kernel_size=1),
            ComplexBatchNorm(C1 // reduction_ratio),
            CReLU(),
            ComplexConv2d(C1 // reduction_ratio, C1, kernel_size=1),
        )
        self.bn_att_cross = nn.BatchNorm2d(C1, momentum=0.01, track_running_stats=True)

        # 3. 后处理融合网络
        self.post_process = nn.Sequential(
            ComplexConv2d(C1, C1 // 2, kernel_size=(1, 3), padding=(0, 1)),
            ComplexBatchNorm(C1 // 2),
            CReLU(),
            ComplexConv2d(C1 // 2, C1, kernel_size=(1, 3), padding=(0, 1)),
            ComplexBatchNorm(C1),
            CReLU()
        )

    def compute_attention_weights(self, x, att_conv, bn_layer):
        complex_att = att_conv(x)
        real, imag = split_real_imag(complex_att)
        magnitude = torch.sqrt(real ** 2 + imag ** 2 + 1e-8)
        magnitude_norm = bn_layer(magnitude)
        att_weights = torch.sigmoid(magnitude_norm)
        return torch.cat([att_weights, att_weights], dim=1)

    def forward(self, x_range, x_doppler):
        # 1. 计算单域注意力权重
        att_range_single = self.compute_attention_weights(
            x_range, self.single_att_range, self.bn_att_range
        )
        att_doppler_single = self.compute_attention_weights(
            x_doppler, self.single_att_doppler, self.bn_att_doppler
        )

        # 2. 计算跨域注意力权重
        concatenated = complex_concat(x_range, x_doppler)
        complex_cross_att = self.cross_att(concatenated)
        real_cross, imag_cross = split_real_imag(complex_cross_att)
        magnitude_cross = torch.sqrt(real_cross ** 2 + imag_cross ** 2 + 1e-8)
        magnitude_cross_norm = self.bn_att_cross(magnitude_cross)
        att_cross = torch.sigmoid(magnitude_cross_norm)

        # 全流程变量暂存（用于特征图可视化）
        self.saved_att_range = att_range_single
        self.saved_att_doppler = att_doppler_single
        self.saved_g_cross = att_cross

        att_cross_complex = torch.cat([att_cross, att_cross], dim=1)

        # 3. 双注意力门控融合 (Soft AND 逻辑)
        att_range_final = att_range_single * att_cross_complex
        att_doppler_final = att_doppler_single * att_cross_complex

        # 4. 特征加权与相加
        fused = att_range_final * x_range + att_doppler_final * x_doppler

        # 5. 后处理增强
        return self.post_process(fused)


class DetectionLayer(nn.Module):
    """检测层：适配两个阶段的特征输入"""
    def __init__(self, AdaptiveAvgPool_channel):
        super().__init__()
        self.align = nn.AdaptiveAvgPool2d((AdaptiveAvgPool_channel, None))
        self.complex_processor = nn.Sequential(
            ComplexConv2d(48, 64, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),  # 16+32=48
            ComplexBatchNorm(64),
            CReLU(),
            ComplexConv2d(64, 64, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            ComplexBatchNorm(64),
            CReLU()
        )
        self.real_processor = nn.Sequential(
            nn.Conv2d(64, 2, kernel_size=(1, 1), stride=(1, 1))
        )

    def forward(self, fused1, fused2):
        fused1_align = self.align(fused1)
        fused2_align = self.align(fused2)

        r1, i1 = split_real_imag(fused1_align)
        r2, i2 = split_real_imag(fused2_align)

        merged_real = torch.cat([r1, r2], dim=1)
        merged_imag = torch.cat([i1, i2], dim=1)
        fused_all = merge_real_imag(merged_real, merged_imag)

        processed = self.complex_processor(fused_all)
        real_processed, imag_processed = split_real_imag(processed)
        mod = torch.sqrt(real_processed ** 2 + imag_processed ** 2 + 1e-8)
        reduced = self.real_processor(mod)
        prob = F.softmax(reduced, dim=1)

        return {
            "prob_map": prob,
            "fused1_align": fused1_align,
            "fused2_align": fused2_align,
            "mod": mod,
            "reduced": reduced,
            "processed": processed
        }


# ===================== 完整的 MFFDetector =====================
class MFFDetector(nn.Module):
    """两阶段跨域注意力多特征融合检测器"""
    def __init__(self, seq_input_H=512, align_H=16, seed=42):
        super().__init__()
        # 仅在顶层模型初始化开始前设置一次随机种子，确保各分支初始化权重各不相同且整体可复现
        if seed is not None:
            set_seed(seed)

        self.seq_input_H = seq_input_H
        self.align_H = align_H

        # Step 1：第一阶段特征提取
        self.range_extract1 = FeatureExtractionModule(in_channels=1, out_channels=16)
        self.doppler_extract1 = FeatureExtractionModule(in_channels=1, out_channels=16)

        # Step 2：第二阶段特征提取（基于第一阶段输出）
        self.range_extract2 = FeatureExtractionModule(in_channels=16, out_channels=32)
        self.doppler_extract2 = FeatureExtractionModule(in_channels=16, out_channels=32)

        # Step 1：第一阶段序列特征提取
        self.range_seq1 = SequenceFeatureExtractionModule(16, input_H=self.seq_input_H)
        self.doppler_seq1 = SequenceFeatureExtractionModule(16, input_H=self.seq_input_H)

        # Step 2：第二阶段序列特征提取
        self.range_seq2 = SequenceFeatureExtractionModule(32, input_H=self.seq_input_H)
        self.doppler_seq2 = SequenceFeatureExtractionModule(32, input_H=self.seq_input_H)

        # 特征融合模块（两个阶段）
        self.fuse1 = CrossDomainAttentionFusion(C1=16, reduction_ratio=4)
        self.fuse2 = CrossDomainAttentionFusion(C1=32, reduction_ratio=4)

        # 检测层（适配两个阶段的融合特征）
        self.detector = DetectionLayer(AdaptiveAvgPool_channel=self.align_H)

        # 特征图缓存（仅推理/测试时使用）
        self.feature_cache = {}

    def forward(self, range_input, doppler_input, threshold=None, return_logits=False):
        # Step 1: 第一阶段特征提取与融合
        range_1 = self.range_extract1(range_input)
        doppler_1 = self.doppler_extract1(doppler_input)
        seq_1_range = self.range_seq1(range_1)
        seq_1_doppler = self.doppler_seq1(doppler_1)
        fused1 = self.fuse1(seq_1_range, seq_1_doppler)

        if not self.training:
            self.feature_cache["raw_range"] = range_input.detach().cpu()
            self.feature_cache["raw_doppler"] = doppler_input.detach().cpu()
            self.feature_cache["att_range_1"] = self.fuse1.saved_att_range.detach().cpu()
            self.feature_cache["att_doppler_1"] = self.fuse1.saved_att_doppler.detach().cpu()

        # Step 2: 第二阶段特征提取与融合
        range_2 = self.range_extract2(range_1)
        doppler_2 = self.doppler_extract2(doppler_1)
        seq_2_range = self.range_seq2(range_2)
        seq_2_doppler = self.doppler_seq2(doppler_2)
        fused2 = self.fuse2(seq_2_range, seq_2_doppler)

        if not self.training:
            self.feature_cache["g_cross_2"] = self.fuse2.saved_g_cross.detach().cpu()
            self.feature_cache["fused_final"] = fused2.detach().cpu()

        # 检测层（获取原始 logits 与概率图）
        detector_output = self.detector(fused1, fused2)
        prob_map = detector_output["prob_map"]
        logits = detector_output["reduced"]  # [B, 2, 16, W] 未经过 Softmax 的原始输出

        if not self.training:
            self.feature_cache["fused1_align"] = detector_output["fused1_align"].detach().cpu()
            self.feature_cache["fused2_align"] = detector_output["fused2_align"].detach().cpu()
            self.feature_cache["mod"] = detector_output["mod"].detach().cpu()
            self.feature_cache["reduced"] = logits.detach().cpu()
            self.feature_cache["processed"] = detector_output["processed"].detach().cpu()
            self.feature_cache["prob_map"] = prob_map.detach().cpu()

        threshold = 0.5 if threshold is None else threshold
        detection_result = (prob_map[:, 1] > threshold).float()

        if return_logits:
            return prob_map, detection_result, logits
        return prob_map, detection_result



    def get_cached_features(self):
        """返回缓存的特征图（仅测试后调用）"""
        return self.feature_cache.copy()

    def clear_feature_cache(self):
        """清空特征图缓存（避免内存占用）"""
        self.feature_cache.clear()