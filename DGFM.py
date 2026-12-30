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
class diff(nn.Module):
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
        opt_out = opt + opt * attn_opt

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
        x = torch.cat([opt, sar], dim=1)
        weight = self.gate(x)
        fused = weight * opt + (1 - weight) * sar
        return fused

class InputFusion(nn.Module):

    def __init__(self, channels=32):
        super().__init__()
        self.sar = FeatureExtraction(in_channels=3,out_channels=channels)
        self.opt = FeatureExtraction(in_channels=3,out_channels=channels)
        self.diff = diff(channels)
        self.fusion = GatedFusion(channels)
        self.out = nn.Conv2d(channels,3,kernel_size=1,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self, s1, s2):
        sar_feat = self.sar(s1)
        opt_feat = self.opt(s2)
        opt_feat, sar_feat = self.diff(opt_feat,sar_feat)
        fused_feat = self.fusion(opt_feat,sar_feat)
        fused_feat = self.out(fused_feat)
        output = s2 + fused_feat
        return output