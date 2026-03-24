import torch
import torch.nn as nn
import torch.nn.functional as F

# Depthwise Separable Convolution
class DSConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DSConv, self).__init__()

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False
        )

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return F.relu(x)


class ShrinkNet(nn.Module):
    def __init__(self, num_classes=10):
        super(ShrinkNet, self).__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.blocks = nn.Sequential(
            DSConv(16, 32, stride=1),
            DSConv(32, 64, stride=2),
            DSConv(64, 128, stride=2),
            DSConv(128, 128, stride=1),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)