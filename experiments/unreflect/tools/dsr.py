"""DSRNet-S (mingcv/DSRNet, Apache-2.0) re-declared for export: same layers and
parameter names as the upstream models/arch/{dsrnet,lrm}.py, with the custom
autograd LayerNorm replaced by plain ops, and the VGG19 feature extractor folded in."""
import torch
import torch.nn as nn
from torchvision import models


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        d = x - mu
        var = (d * d).mean(1, keepdim=True)
        y = d / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def __init__(self, c):  # c = channels per half; fixed so the export gets constant slices
        super().__init__()
        self.c = c

    def forward(self, x):
        return x[:, :self.c] * x[:, self.c:]


class CABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        return x * self.ca(x)


class DualStreamGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x, y):
        c = self.c
        return x[:, :c] * y[:, c:], y[:, :c] * x[:, c:]


class DualStreamSeq(nn.Sequential):
    def forward(self, x, y=None):
        y = y if y is not None else x
        for module in self:
            x, y = module(x, y)
        return x, y


class DualStreamBlock(nn.Module):  # shared weights for both streams (dsrnet.py)
    def __init__(self, *args):
        super().__init__()
        self.seq = nn.Sequential(*args)

    def forward(self, x, y):
        return self.seq(x), self.seq(y)


class DualStreamBlockLR(nn.Module):  # lrm.py variant: same modules registered twice
    def __init__(self, *args):
        super().__init__()
        self.seq_l = nn.Sequential(*args)
        self.seq_r = nn.Sequential(*args)

    def forward(self, x, y):
        return self.seq_l(x), self.seq_r(y)


class MuGIBlock(nn.Module):
    def __init__(self, c, block=DualStreamBlock, shared_b=False):
        super().__init__()
        self.shared_b = shared_b
        self.block1 = DualStreamSeq(
            block(LayerNorm2d(c), nn.Conv2d(c, c * 2, 1), nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)),
            DualStreamGate(c),
            block(CABlock(c)),
            block(nn.Conv2d(c, c, 1)))
        self.a_l = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.a_r = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.block2 = DualStreamSeq(
            block(LayerNorm2d(c), nn.Conv2d(c, c * 2, 1)),
            DualStreamGate(c),
            block(nn.Conv2d(c, c, 1)))
        if shared_b:
            self.b = nn.Parameter(torch.zeros((1, c, 1, 1)))
        else:
            self.b_l = nn.Parameter(torch.zeros((1, c, 1, 1)))
            self.b_r = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp_l, inp_r):
        x, y = self.block1(inp_l, inp_r)
        x_skip, y_skip = inp_l + x * self.a_l, inp_r + y * self.a_r
        x, y = self.block2(x_skip, y_skip)
        if self.shared_b:
            return x_skip + x * self.b, y_skip + y * self.b
        return x_skip + x * self.b_l, y_skip + y * self.b_r


class SinBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block1 = nn.Sequential(
            LayerNorm2d(c), nn.Conv2d(c, c * 2, 1), nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2),
            SimpleGate(c), CABlock(c), nn.Conv2d(c, c, 1))
        self.block2 = nn.Sequential(LayerNorm2d(c), nn.Conv2d(c, c * 2, 1), SimpleGate(c), nn.Conv2d(c, c, 1))
        self.a = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.b = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x_skip = inp + self.block1(inp) * self.a
        return x_skip + self.block2(x_skip) * self.b


class LRM(nn.Module):
    def __init__(self, in_channels, num_blocks):
        super().__init__()
        ch = in_channels * 2
        self.intro = DualStreamBlockLR(nn.Conv2d(in_channels, ch, 1))
        self.blocks_inter = DualStreamSeq(*[MuGIBlock(ch, DualStreamBlockLR) for _ in range(num_blocks[0])])
        self.blocks_merge = nn.Sequential(*[SinBlock(ch * 2) for _ in range(num_blocks[1])])
        self.tail = nn.Sequential(nn.Conv2d(ch * 2, 3, 3, padding=1), nn.Tanh())

    def forward(self, ft, fr):
        ft, fr = self.intro(ft, fr)
        ft, fr = self.blocks_inter(ft, fr)
        return self.tail(self.blocks_merge(torch.cat([ft, fr], dim=1)))


class FeaturePyramidVGG(nn.Module):
    def __init__(self, out_channels=64, shared_b=False):
        super().__init__()
        B = DualStreamBlock
        M = lambda c: MuGIBlock(c, shared_b=shared_b)
        self.block5 = DualStreamSeq(M(512), B(nn.UpsamplingBilinear2d(scale_factor=2.0)))
        self.block4 = DualStreamSeq(M(512))
        self.ch_map4 = DualStreamSeq(B(nn.Conv2d(1024, 1024, 1), nn.PixelShuffle(2)), M(256))
        self.block3 = DualStreamSeq(M(256))
        self.ch_map3 = DualStreamSeq(B(nn.Conv2d(512, 512, 1), nn.PixelShuffle(2)), M(128))
        self.block2 = DualStreamSeq(M(128))
        self.ch_map2 = DualStreamSeq(B(nn.Conv2d(256, 256, 1), nn.PixelShuffle(2)), M(64))
        self.block1 = DualStreamSeq(M(64))
        self.ch_map1 = DualStreamSeq(B(nn.Conv2d(128, 128, 1)), M(128), B(nn.Conv2d(128, 32, 1)), M(32))
        self.block_intro = DualStreamSeq(B(nn.Conv2d(3, 32, 3, padding=1)), M(32))
        self.ch_map0 = B(nn.Conv2d(64, out_channels, 1))

    def forward(self, inp, vgg_feats):
        vf1, vf2, vf3, vf4, vf5 = vgg_feats
        f5_l, f5_r = self.block5(vf5)
        f4_l, f4_r = self.block4(vf4)
        f4_l, f4_r = self.ch_map4(torch.cat([f5_l, f4_l], 1), torch.cat([f5_r, f4_r], 1))
        f3_l, f3_r = self.block3(vf3)
        f3_l, f3_r = self.ch_map3(torch.cat([f4_l, f3_l], 1), torch.cat([f4_r, f3_r], 1))
        f2_l, f2_r = self.block2(vf2)
        f2_l, f2_r = self.ch_map2(torch.cat([f3_l, f2_l], 1), torch.cat([f3_r, f2_r], 1))
        f1_l, f1_r = self.block1(vf1)
        f1_l, f1_r = self.ch_map1(torch.cat([f2_l, f1_l], 1), torch.cat([f2_r, f1_r], 1))
        f0_l, f0_r = self.block_intro(inp, inp)
        return self.ch_map0(torch.cat([f1_l, f0_l], 1), torch.cat([f1_r, f0_r], 1))


class DSRNet(nn.Module):
    def __init__(self, width=32, middle_blk_num=4, enc_blk_nums=(2, 2, 2), dec_blk_nums=(2, 2, 2), lrm_blk_nums=(2, 4),
                 shared_b=False):
        super().__init__()
        MuGI = lambda c: MuGIBlock(c, shared_b=shared_b)
        self.intro = FeaturePyramidVGG(width, shared_b)
        self.ending = DualStreamBlock(nn.Conv2d(width, 3, 3, padding=1))
        self.encoders, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.ups, self.downs = nn.ModuleList(), nn.ModuleList()
        self.lrm = LRM(width, lrm_blk_nums)
        c = width
        for num in enc_blk_nums:
            self.encoders.append(DualStreamSeq(*[MuGI(c) for _ in range(num)]))
            self.downs.append(DualStreamBlock(nn.Conv2d(c, c * 2, 2, 2)))
            c *= 2
        self.middle_blks = DualStreamSeq(*[MuGI(c) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(DualStreamBlock(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(DualStreamSeq(*[MuGI(c) for _ in range(num)]))

    def forward(self, inp, feats):
        x, y = self.intro(inp, feats)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x, y = encoder(x, y)
            encs.append((x, y))
            x, y = down(x, y)
        x, y = self.middle_blks(x, y)
        for decoder, up, (ex, ey) in zip(self.decoders, self.ups, encs[::-1]):
            x, y = up(x, y)
            x, y = decoder(x + ex, y + ey)
        return self.ending(x, y)  # (transmission, reflection); the LRM residue isn't needed for display


class Separator(nn.Module):
    """RGB in [0,1], NCHW, H and W multiples of 32 -> (scene, reflection), both clamped to [0,1]."""
    def __init__(self, weight_path, variant='s'):
        super().__init__()
        self.vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:30]
        self.net = DSRNet() if variant == 's' else DSRNet(64, 12, (2, 2, 4, 8), (2, 2, 2, 2), (2, 2) if variant == 'l_nature' else (2, 4), True)
        sd = torch.load(weight_path, map_location='cpu', weights_only=True)
        missing, unexpected = self.net.load_state_dict(sd, strict=True)
        self.taps = (2, 7, 12, 21, 30)

    def forward(self, x):
        feats, h = [], x
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if i + 1 in self.taps:
                feats.append(h)
        t, r = self.net(x, feats)
        return t.clamp(0, 1), r.clamp(0, 1)
