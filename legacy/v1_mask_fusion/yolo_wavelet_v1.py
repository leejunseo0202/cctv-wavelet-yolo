from torch.cuda.amp import autocast
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward

# 🌟 데이터 로더에서 만든 마스크를 담아둘 글로벌 통로
GLOBAL_WAVELET_MASK = None

class WaveletFusionBlock(nn.Module):
    def __init__(self): # 인자가 필요 없어졌습니다!
        super().__init__()
        self.register_buffer('wavelet_mask', torch.full((1, 1, 80, 80), 0.5))
        
    def forward(self, x):
        # 🌟 Concat 블록이 합쳐준 텐서를 절반(채널)으로 쪼개서 가져옵니다.
        x_yolo, x_wavelet = torch.chunk(x, 2, dim=1) 
        
        mask_to_use = GLOBAL_WAVELET_MASK
        if mask_to_use is None:
            mask_to_use = self.wavelet_mask
        
        B, C, H, W = x_yolo.shape
        if mask_to_use.shape[-2:] != (H, W):
            mask_to_use = F.interpolate(mask_to_use, size=(H, W), mode='bilinear', align_corners=False)
            
        mask_to_use = 0.3 + (0.7 * mask_to_use)
        yolo_mask = 1.0 - mask_to_use
        
        x_yolo_prior = x_yolo * yolo_mask
        x_wavelet_prior = x_wavelet * mask_to_use
        
        # 🌟 계산된 텐서를 다시 이어 붙여서 내보냅니다. (이후 YAML의 Conv가 압축함)
        return torch.cat([x_yolo_prior, x_wavelet_prior], dim=1)
        
class WTCBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.dwt = DWTForward(J=1, wave='haar')
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True)
        )
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, x):
        # 1. 현재 들어온 텐서의 타입 기억 (AMP 중이면 float16)
        orig_dtype = x.dtype 
        
        # 2. 🌟 웨이블릿 라이브러리가 에러를 내지 않도록 잠시 AMP를 끄고 FP32로 강제 변환
        with autocast(enabled=False):
            yl, yh = self.dwt(x.float())
            yh_tensor = yh[0].view(x.size(0), -1, yh[0].shape[-2], yh[0].shape[-1])
            
        # 3. 🌟 다시 원래 타입(float16)으로 복구하여 이후 YOLO 레이어들이 당황하지 않게 함
        yh_tensor = yh_tensor.to(orig_dtype)
        
        edge_features = self.edge_conv(yh_tensor)
        return self.upsample(edge_features)


# ==========================================
# 2. 4-Scale 백본 (P2 ~ P5 출력)
# ==========================================
class WaveletYOLOBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # YOLOv8-nano 기준 채널 수: 16, 32, 64, 128, 256
        self.p1_conv = Conv(3, 16, k=3, s=2, p=1)
        
        self.p2_conv = Conv(16, 32, k=3, s=2, p=1)
        self.p2_c2f = C2f(32, 32, n=1)
        self.p2_wtc = WTCBlock(32)
        self.p2_fusion = WaveletFusionBlock(32, default_size=160)
        
        self.p3_conv = Conv(32, 64, k=3, s=2, p=1)
        self.p3_c2f = C2f(64, 64, n=2)
        self.p3_wtc = WTCBlock(64)
        self.p3_fusion = WaveletFusionBlock(64, default_size=80)
        
        self.p4_conv = Conv(64, 128, k=3, s=2, p=1)
        self.p4_c2f = C2f(128, 128, n=2)
        
        self.p5_conv = Conv(128, 256, k=3, s=2, p=1)
        self.p5_c2f = C2f(256, 256, n=1)

    # 마스크 주입을 받을 수 있도록 mask_p2, mask_p3 인자 추가
    def forward(self, x, mask_p2=None, mask_p3=None):
        x = self.p1_conv(x)
        
        x_p2_base = self.p2_c2f(self.p2_conv(x))
        x_p2_wavelet = self.p2_wtc(x_p2_base)
        p2_out = self.p2_fusion(x_p2_base, x_p2_wavelet, custom_mask=mask_p2) 
        
        x_p3_base = self.p3_c2f(self.p3_conv(p2_out))
        x_p3_wavelet = self.p3_wtc(x_p3_base)
        p3_out = self.p3_fusion(x_p3_base, x_p3_wavelet, custom_mask=mask_p3) 
        
        p4_out = self.p4_c2f(self.p4_conv(p3_out))
        p5_out = self.p5_c2f(self.p5_conv(p4_out))
        
        # P2를 버리지 않고 그대로 리스트에 담아 Neck으로 보냅니다.
        return [p2_out, p3_out, p4_out, p5_out]

# ==========================================
# 3. 4-Scale PANet Neck (잃어버린 P2를 살려내는 구간)
# ==========================================
class FourScaleNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.concat = Concat(dimension=1)
        
        # [Top-Down 1] P5(256) + P4(128) -> N4(128)
        self.td_c2f_4 = C2f(256 + 128, 128, n=1)
        # [Top-Down 2] N4(128) + P3(64) -> N3(64)
        self.td_c2f_3 = C2f(128 + 64, 64, n=1)
        # 🌟 [Top-Down 3 - NEW!] N3(64) + P2(32) -> N2(32)
        self.td_c2f_2 = C2f(64 + 32, 32, n=1)
        
        # [Bottom-Up 1 - NEW!] N2(32) -> N3 합체
        self.bu_conv_2 = Conv(32, 32, k=3, s=2, p=1)
        self.bu_c2f_3 = C2f(32 + 64, 64, n=1)
        # [Bottom-Up 2] N3(64) -> N4 합체
        self.bu_conv_3 = Conv(64, 64, k=3, s=2, p=1)
        self.bu_c2f_4 = C2f(64 + 128, 128, n=1)
        # [Bottom-Up 3] N4(128) -> N5 합체
        self.bu_conv_4 = Conv(128, 128, k=3, s=2, p=1)
        self.bu_c2f_5 = C2f(128 + 256, 256, n=1)

    def forward(self, features):
        p2, p3, p4, p5 = features  # 백본에서 넘어온 4가닥의 특징선

        # === Top-Down 경로 ===
        up_p5 = self.upsample(p5)
        n4 = self.td_c2f_4(self.concat([up_p5, p4]))
        
        up_n4 = self.upsample(n4)
        n3 = self.td_c2f_3(self.concat([up_n4, p3]))
        
        # 🌟 초소형 객체를 잡기 위해 P2까지 내려감
        up_n3 = self.upsample(n3)
        n2 = self.td_c2f_2(self.concat([up_n3, p2])) 
        
        # === Bottom-Up 경로 ===
        down_n2 = self.bu_conv_2(n2)
        out3 = self.bu_c2f_3(self.concat([down_n2, n3]))
        
        down_out3 = self.bu_conv_3(out3)
        out4 = self.bu_c2f_4(self.concat([down_out3, n4]))
        
        down_out4 = self.bu_conv_4(out4)
        out5 = self.bu_c2f_5(self.concat([down_out4, p5]))
        
        # 탐지 헤드(Detect Head)로 4개의 스케일을 전달
        return [n2, out3, out4, out5]

# ==========================================
# 4. 전체 모델 조립 (Backbone + Neck)
# ==========================================
class FourScaleWaveletYOLO(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = WaveletYOLOBackbone()
        self.neck = FourScaleNeck()
        self.args = None  
        self.names = None 
        self.yaml = None

    def forward(self, x, mask_p2=None, mask_p3=None):
        # 1. 마스크와 함께 이미지가 백본을 통과
        backbone_outs = self.backbone(x, mask_p2, mask_p3)
        
        # 2. 4개의 스케일이 목 구조를 통과하며 정보 교환
        neck_outs = self.neck(backbone_outs)
        
        return neck_outs