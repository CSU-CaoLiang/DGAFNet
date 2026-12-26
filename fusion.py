import torch
import torch.nn as nn
class FeatureExtraction(nn.Module):

    def __init__(self, in_channels=3, out_channels=32):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        x = self.conv(x)

        return x
class SFM(nn.Module):
    def __init__(self, channels=32, reduction=16):
        super().__init__()
        # 全局最大池化
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        mid_channels = max(32, channels // reduction)
        self.sconv = nn.Sequential(
            nn.Conv2d(channels,mid_channels,kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid_channels,channels,kernel_size=1))
    def forward(self, opt, sar):
        diff_opt = opt - sar
        s_opt = self.maxpool(diff_opt)
        z_opt = self.sconv(s_opt)
        attn_opt = torch.sigmoid(z_opt)
        # 4. 光学特征增强
        opt_out = opt + opt * attn_opt

        # 5. 计算SAR特征与光学特征之间的差异
        diff_sar = sar - opt
        s_sar = self.maxpool(diff_sar)
        z_sar = self.sconv(s_sar)
        attn_sar = torch.sigmoid(z_sar)
        sar_out = sar + sar * attn_sar
        return opt_out, sar_out

class GatedFusion(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2,channels,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid())
    def forward(self, opt, sar):
        # 1. 拼接两路特征
        x = torch.cat([opt, sar], dim=1)
        # 2. 学习融合权重
        weight = self.gate(x)
        # 3. 自适应加权融合
        fused = weight * opt + (1 - weight) * sar
        return fused

class InputFusion(nn.Module):

    def __init__(self, channels=32):
        super().__init__()
        self.sar = FeatureExtraction(in_channels=3,out_channels=channels)
        # 2. 光学浅层特征提取
        self.opt = FeatureExtraction(in_channels=3,out_channels=channels)
        # 3. SFM特征增强
        self.sfm = SFM(channels)
        # 4. 门控特征融合
        self.fusion = GatedFusion(channels)
        # 5. 将32通道特征映射回3通道
        self.out = nn.Conv2d(channels,3,kernel_size=1,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self, s1, s2):
        # 分别提取浅层特征
        sar_feat = self.sar(s1)
        opt_feat = self.opt(s2)
        # SFM差异增强
        opt_feat, sar_feat = self.sfm(opt_feat,sar_feat)
        # 门控融合
        fused_feat = self.fusion(opt_feat,sar_feat)
        # 32通道映射为3通道
        fused_feat = self.out(fused_feat)
        # 残差连接
        output = s2 + fused_feat
        return output