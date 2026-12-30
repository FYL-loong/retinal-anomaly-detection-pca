"""Three-level U-Net compatible with the AU3605_FinalPro vessel checkpoints.

Architecture and state-dict naming reference (une-glace):
https://github.com/une-glace/AU3605_FinalPro/blob/92cd695ba5694d8b2630f8b4e48f4cce1b43a960/models/vessel_seg_net.py
The course baseline used the upstream implementation. This distribution
constructs the layers from channel widths and retains checkpoint key names.
"""
from collections import OrderedDict

import torch
from torch import nn


def block(inputs, outputs):
    layers = []
    for width in (inputs, outputs):
        layers.extend([nn.Conv2d(width, outputs, 3, padding=1, bias=False),
                       nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)])
    return nn.Sequential(OrderedDict(conv=nn.Sequential(*layers)))


class VesselSegNet(nn.Module):
    widths = (64, 128, 256)

    def __init__(self):
        super().__init__()
        channels = 3
        for stage, width in enumerate(self.widths, 1):
            self.add_module(f"enc{stage}", block(channels, width))
            channels = width
        self.bottleneck = block(channels, 2 * channels)
        for stage, width in reversed(list(enumerate(self.widths, 1))):
            self.add_module(f"up{stage}", nn.ConvTranspose2d(2*width, width, 2, stride=2))
            self.add_module(f"dec{stage}", block(2*width, width))
        self.out_conv = nn.Conv2d(self.widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for stage in range(1, len(self.widths)+1):
            features = getattr(self, f"enc{stage}")(x)
            skips.append(features)
            x = nn.functional.max_pool2d(features, 2)
        x = self.bottleneck(x)
        while skips:
            stage = len(skips)
            x = getattr(self, f"up{stage}")(x)
            x = getattr(self, f"dec{stage}")(torch.cat((x, skips.pop()), dim=1))
        return self.out_conv(x)
