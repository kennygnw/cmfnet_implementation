import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------
# Basic lightweight blocks
# --------------------------

class PW_LReLU_IN(nn.Module):
    """
    Point-wise (1x1) Conv -> LeakyReLU -> InstanceNorm
    Exactly the blue/yellow/pink stack in the CRM figure.
    """
    def __init__(self, in_ch, out_ch, negative_slope=0.01):
        super().__init__()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)

    def forward(self, x):
        return self.norm(self.act(self.pw(x)))


class PWConvBlock(nn.Module):
    """
    1x1 point-wise conv + IN + ReLU
    This matches the paper's heavy use of 1x1 conv for ultra-lightweight design.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class PWStack(nn.Module):
    """
    Stacked point-wise conv blocks.
    """
    def __init__(self, in_ch, hidden_ch, out_ch, depth=1):
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(depth - 1):
            layers.append(PWConvBlock(ch, hidden_ch))
            ch = hidden_ch
        layers.append(PWConvBlock(ch, out_ch))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# --------------------------
# CRM: Color Recovery Module
# --------------------------

class ColorRecoveryModule(nn.Module):
    """
    CRM matching the paper figure.

    Flow:
      x -> Split(R,G,B)
      R,G,B each -> PW+LReLU+IN
      diffs: (R-G), (B-G)
      diffs each -> PW
      concat diffs -> D
      skip: x -> PW
      output = (Rfeat + Gfeat + Bfeat) + skip + D
    """
    def __init__(self, ch=2, negative_slope=0.01):
        super().__init__()
        # Per-channel lightweight processing blocks
        self.proc_r = PW_LReLU_IN(1, ch, negative_slope)
        self.proc_g = PW_LReLU_IN(1, ch, negative_slope)
        self.proc_b = PW_LReLU_IN(1, ch, negative_slope)

        # PW conv on difference maps (two blue PW CONV in diagram)
        self.diff_rg_pw = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.diff_bg_pw = nn.Conv2d(ch, ch, kernel_size=1, bias=False)

        # Optional norm/act after diff PW (diagram doesn’t show it, so omitted)
        # If you want, you can wrap these with PW_LReLU_IN instead.

        # Skip path PW conv (bottom PW CONV in diagram)
        self.original_input_conv = nn.Conv2d(3, ch, kernel_size=1, bias=False)

        # Final mixing after concatenation (diagram just shows "C" then output,
        # so we keep it simple and lightweight: 1x1 to ch)
        self.fuse_pw = nn.Conv2d(2 * ch, ch, kernel_size=1, bias=False)

    def forward(self, x):
        # x: [B,3,H,W]
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # Per-channel features
        feature_r = self.proc_r(r)   # [B,ch,H,W]
        feature_g = self.proc_g(g)   # [B,ch,H,W]
        feature_b = self.proc_b(b)   # [B,ch,H,W]

        # Differences (subtract circles)
        d_rg = feature_r - feature_g
        d_bg = feature_b - feature_g

        # PW conv on diffs (two PW CONV blocks)
        d_rg = self.diff_rg_pw(d_rg)
        d_bg = self.diff_bg_pw(d_bg)
        
        # Skip PW conv
        original_input = self.original_input_conv(x)                  # [B,ch,H,W]

        # original input plus per channel feature
        original_plus_feature = original_input + feature_r + feature_g + feature_b

        # Concatenate diffs (C)
        d_cat = torch.cat([original_plus_feature, d_rg, d_bg], dim=1)   # [B,3ch,H,W]
        print(f"CRM shape: {d_cat.shape}")
        return d_cat


# --------------------------
# MFEM: Multi-scale Feature Extraction Module
# --------------------------

class PWConvLReLU(nn.Module):
    """PW (1x1) conv + LeakyReLU, matching blue+yellow blocks."""
    def __init__(self, in_ch, out_ch, negative_slope=0.01):
        super().__init__()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x):
        return self.act(self.pw(x))
    
class MFEM(nn.Module):
    """
    MFEM matching the paper figure (c).

    Input:  [B, C_in, H, W]
    Output: [B, C_out, H, W]  (after final PW fusion)

    Steps:
      x -> PWConv+LReLU  (base feature)
      branches:
        pool2 -> PWConv+LReLU -> upsample
        pool4 -> PWConv+LReLU -> upsample
        pool8 -> PWConv+LReLU -> upsample
      concat(base, up2, up4, up8)
      -> final PWConv fuse
    """
    def __init__(self, C_in=3, C_branch=None, C_out=None, negative_slope=0.01):
        super().__init__()

        # If not specified, keep widths tiny and consistent
        C_branch = C_branch if C_branch is not None else C_in
        C_out    = C_out if C_out is not None else C_in

        # Left PW conv before pooling
        self.pre = PWConvLReLU(C_in, C_in, negative_slope)

        # Branch PW convs after pooling
        self.b2 = PWConvLReLU(C_in, C_branch, negative_slope)
        self.b4 = PWConvLReLU(C_in, C_branch, negative_slope)
        self.b8 = PWConvLReLU(C_in, C_branch, negative_slope)

        # Final fuse PW conv after concatenation
        # concat channels = base(C_in) + 3 * C_branch
        self.fuse = nn.Conv2d(C_in + 3 * C_branch, C_out, kernel_size=1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape

        # Base feature (skip path into concat)
        base = self.pre(x)  # [B, C_in, H, W] -> 3*ch

        # --- multi-scale pooling branches ---
        # scale 1/2
        p2 = F.avg_pool2d(base, kernel_size=2, stride=2)   # [B, C_in, H/2, W/2]
        f2 = self.b2(p2)
        u2 = F.interpolate(f2, size=(H, W), mode="bilinear", align_corners=False)

        # scale 1/4
        p4 = F.avg_pool2d(base, kernel_size=4, stride=4)   # [B, C_in, H/4, W/4]
        f4 = self.b4(p4)
        u4 = F.interpolate(f4, size=(H, W), mode="bilinear", align_corners=False)

        # scale 1/8
        p8 = F.avg_pool2d(base, kernel_size=8, stride=8)   # [B, C_in, H/8, W/8]
        f8 = self.b8(p8)
        u8 = F.interpolate(f8, size=(H, W), mode="bilinear", align_corners=False)

        # Concatenate multi-scale features + base (circle C)
        cat = torch.cat([base, u2, u4, u8], dim=1)

        # Final PW fuse
        out = self.fuse(cat)  # [B, C_out, H, W]
        return out


class DW_LReLU_PW_IN_PW(nn.Module):
    """
    One FFM branch:
      DW CONV -> LeakyReLU -> PW CONV -> InstanceNorm -> PW CONV
    """
    def __init__(self, in_ch, mid_ch=None, out_ch=None, negative_slope=0.01):
        super().__init__()
        mid_ch = mid_ch if mid_ch is not None else in_ch
        out_ch = out_ch if out_ch is not None else in_ch

        # Depth-wise conv: groups=in_ch makes it DW
        self.dw = nn.Conv2d(
            in_ch, in_ch,
            kernel_size=3, padding=1,
            groups=in_ch, bias=False
        )
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

        # Point-wise conv (1x1)
        self.pw1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)

        # Instance norm after pw1 (pink block)
        self.inorm = nn.InstanceNorm2d(mid_ch, affine=True)

        # Final point-wise conv
        self.pw2 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.dw(x)
        x = self.act(x)
        x = self.pw1(x)
        x = self.inorm(x)
        x = self.pw2(x)
        return x


class FeatureFusionModule(nn.Module):
    """
    FFM matching paper figure (d).

    Inputs:
      - ideally 3 tensors (from different scales): x1, x2, x3
      - each shape [B, C_in, H, W]

    Output:
      - concatenation of 3 branch outputs:
        [B, 3*C_out, H, W]
    """
    def __init__(self, in_ch, mid_ch=None, out_ch=None, negative_slope=0.01):
        super().__init__()
        self.branch1 = DW_LReLU_PW_IN_PW(in_ch, mid_ch, out_ch, negative_slope)
        self.branch2 = DW_LReLU_PW_IN_PW(in_ch, mid_ch, out_ch, negative_slope)
        self.branch3 = DW_LReLU_PW_IN_PW(in_ch, mid_ch, out_ch, negative_slope)

    def forward(self, x):
        # Allow either a single tensor or a tuple/list of 3 tensors
        if isinstance(x, (list, tuple)):
            assert len(x) == 3, "FFM expects 3 inputs (x1, x2, x3) if a list/tuple is given."
            x1, x2, x3 = x
        else:
            # If only one tensor is provided, reuse it for all three branches
            x1 = x2 = x3 = x

        y1 = self.branch1(x1)
        y2 = self.branch2(x2)
        y3 = self.branch3(x3)

        out = torch.cat([y1, y2, y3], dim=1)  # (C) concatenate
        return out


# --------------------------
# OEM: Output Enhancement Module
# --------------------------

class OEM(nn.Module):
    """
    Output Enhancement Module (OEM) matching paper Fig.(e).

    Inputs:
        x_skip: feature that is gated (bottom long skip into ×)
                shape [B, C_skip, H, W]
        x_aux : feature concatenated with x_skip to generate the gate
                shape [B, C_aux, H, W]

    Flow:
        cat = Concat(x_skip, x_aux)        (C)
        gate = Sigmoid(PW -> LReLU -> PW)
        gated = gate * x_skip             (×)
        out = LReLU(PW(gated))
    """
    def __init__(self, C_skip, C_aux, C_mid=None, C_out=None, negative_slope=0.01):
        super().__init__()
        C_mid = C_mid if C_mid is not None else C_skip
        C_out = C_out if C_out is not None else C_skip

        # Gate generator: PW -> LReLU -> PW -> Sigmoid
        self.gate_pw1 = nn.Conv2d(C_skip + C_aux, C_mid, kernel_size=1, bias=False)
        self.act1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.gate_pw2 = nn.Conv2d(C_mid, C_skip, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

        # Output projection after gating: LReLU -> PW
        self.act2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.out_pw = nn.Conv2d(C_skip, C_out, kernel_size=1, bias=False)

    def forward(self, x_skip, x_aux):
        # 1) Concatenate (C)
        cat = torch.cat([x_skip, x_aux], dim=1)

        # 2) Gate
        gate = self.gate_pw1(cat)
        gate = self.act1(gate)
        gate = self.gate_pw2(gate)
        gate = self.sigmoid(gate)   # [B, C_skip, H, W]

        # 3) Multiply (×) with skip feature
        gated = gate * x_skip

        # 4) Final PW conv
        out = self.out_pw(self.act2(gated))
        return out


# --------------------------
# Full CMFNet
# --------------------------

class CMFNet(nn.Module):
    """
    Full CMFNet following Fig.(a):

      Input
        ├──> CRM ──> PWConv + tanh ──> MFEM ──> PWConv + tanh ──┐
        │                                                     │
        ├──────────────────────── shallow PWConv ─────────────┤
        │                                                     v
        └──────────────────────────────> FFM (3 inputs) ─────> OEM ──> Output(+residual)

    Shapes (if ch = C):
      CRM out: [B, 3C, H, W]
      CRM bridge: [B, C, H, W]
      MFEM out: [B, C, H, W]
      MFEM bridge: [B, C, H, W]
      shallow: [B, C, H, W]
      FFM out (concat 3 branches): [B, 3C, H, W]
      OEM out: [B, 3, H, W]
    """
    def __init__(self, ch=2, negative_slope=0.01, residual=True):
        super().__init__()
        self.ch = ch
        self.residual = residual

        # 1) CRM (your version outputs 3*ch channels)
        self.crm = ColorRecoveryModule(ch=ch, negative_slope=negative_slope)

        # 2) Bridge after CRM: PWConv + tanh
        self.crm_bridge = nn.Conv2d(3 * ch, ch, kernel_size=1, bias=False)
        self.crm_tanh = nn.Tanh()

        # 3) MFEM (input channels = ch)
        self.mfem = MFEM(C_in=ch, C_branch=ch, C_out=ch, negative_slope=negative_slope)

        # 4) Bridge after MFEM: PWConv + tanh
        self.mfem_bridge = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.mfem_tanh = nn.Tanh()

        # 5) Shallow path from input to FFM (match channels)
        self.shallow_pw = nn.Conv2d(3, ch, kernel_size=1, bias=False)

        # 6) FFM expects 3 inputs each with ch channels
        self.ffm = FeatureFusionModule(in_ch=ch, mid_ch=ch, out_ch=ch,
                                          negative_slope=negative_slope)

        # Optional fuse after FFM to make aux width = ch for OEM
        self.ffm_fuse = nn.Conv2d(3 * ch, ch, kernel_size=1, bias=False)

        # 7) OEM: x_skip = shallow (ch), x_aux = fused (ch), output RGB
        self.oem = OEM(C_skip=ch, C_aux=ch, C_mid=ch, C_out=3,
                       negative_slope=negative_slope)

    def forward(self, x):
        # x: [B,3,H,W]
        shallow = self.shallow_pw(x)  # [B,ch,H,W]

        # CRM
        crm_out = self.crm(x)  # [B,3ch,H,W]
        mid = self.crm_tanh(self.crm_bridge(crm_out))  # [B,ch,H,W]

        # MFEM
        mfem_out = self.mfem(mid)  # [B,ch,H,W]
        deep = self.mfem_tanh(self.mfem_bridge(mfem_out))  # [B,ch,H,W]

        # FFM with 3 inputs (shallow, mid, deep)
        ffm_cat = self.ffm([shallow, mid, deep])  # [B,3ch,H,W]
        fused = self.ffm_fuse(ffm_cat)           # [B,ch,H,W]

        # OEM
        enh = self.oem(shallow, fused)  # [B,3,H,W]

        # final output (residual add to input)
        if self.residual:
            return enh + x
        else:
            return enh


# --------------------------
# sanity check
# --------------------------
if __name__ == "__main__":
    model = CMFNet(ch=2)
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print("Output:", y.shape)
    print("Total params:", sum(p.numel() for p in model.parameters()))
