"""
ResNet with a pluggable down-sampling operator, following the official TIPS code
(github.com/sourajitcs/tips, resnet.py):

  * stem = 3x3 conv, stride 1 (no 7x7 / stride-2 stem, so the pooling operator
    controls *every* down-sampling step)
  * inside a down-sampling block, the stride-2 conv is replaced by
        conv(stride 1) -> PoolLayer   (main path)
        PoolLayer -> 1x1 conv         (shortcut path)
  * num_down = how many 2x down-sampling steps the network has
        3 : layer2, layer3, layer4           (CIFAR, 32x32 -> 4x4)
        4 : + layer1
        5 : + after the stem                 (Tiny-ImageNet, 64x64 -> 2x2)
"""
import torch.nn as nn
import torch.nn.functional as F

from pooling import PoolLayer

ARCH_CHOICES = ["resnet18", "resnet34", "resnet50", "resnet101"]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, downsample, pool, lpf, padding_mode):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, 1, 1, bias=False, padding_mode=padding_mode)
        self.bn1 = nn.BatchNorm2d(planes)
        self.pool = PoolLayer(pool, planes, lpf) if downsample else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False, padding_mode=padding_mode)
        self.bn2 = nn.BatchNorm2d(planes)
        self.last_bn = self.bn2

        self.shortcut = nn.Identity()
        if downsample or in_planes != planes:
            layers = [PoolLayer(pool, in_planes, lpf)] if downsample else []
            layers += [nn.Conv2d(in_planes, planes, 1, bias=False), nn.BatchNorm2d(planes)]
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.pool(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, downsample, pool, lpf, padding_mode):
        super().__init__()
        out_planes = planes * self.expansion
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False, padding_mode=padding_mode)
        self.bn2 = nn.BatchNorm2d(planes)
        self.pool = PoolLayer(pool, planes, lpf) if downsample else nn.Identity()
        self.conv3 = nn.Conv2d(planes, out_planes, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)
        self.last_bn = self.bn3

        self.shortcut = nn.Identity()
        if downsample or in_planes != out_planes:
            layers = [PoolLayer(pool, in_planes, lpf)] if downsample else []
            layers += [nn.Conv2d(in_planes, out_planes, 1, bias=False), nn.BatchNorm2d(out_planes)]
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.pool(out)
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, pool="maxpool", lpf=0,
                 num_down=3, padding_mode="zeros", zero_init_residual=True):
        super().__init__()
        if not 3 <= num_down <= 5:
            raise ValueError("num_down must be 3, 4 or 5")
        self.pool_kind, self.lpf, self.padding_mode = pool, lpf, padding_mode
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False, padding_mode=padding_mode)
        self.bn1 = nn.BatchNorm2d(64)
        self.stem_pool = PoolLayer(pool, 64, lpf) if num_down == 5 else nn.Identity()

        self.layer1 = self._make_layer(block, 64, num_blocks[0], downsample=num_down >= 4)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], downsample=True)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], downsample=True)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], downsample=True)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and m.groups == 1:   # TIPS' own depthwise convs keep their init
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, (BasicBlock, Bottleneck)):
                    nn.init.zeros_(m.last_bn.weight)

    def _make_layer(self, block, planes, n, downsample):
        layers = [block(self.in_planes, planes, downsample, self.pool_kind, self.lpf, self.padding_mode)]
        self.in_planes = planes * block.expansion
        for _ in range(1, n):
            layers.append(block(self.in_planes, planes, False, self.pool_kind, self.lpf, self.padding_mode))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.stem_pool(out)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = self.avgpool(out).flatten(1)
        return self.fc(out)


_SPECS = {
    "resnet18": (BasicBlock, [2, 2, 2, 2]),
    "resnet34": (BasicBlock, [3, 4, 6, 3]),
    "resnet50": (Bottleneck, [3, 4, 6, 3]),
    "resnet101": (Bottleneck, [3, 4, 23, 3]),
}


def build_model(arch="resnet18", pool="maxpool", num_classes=10, num_down=3, lpf=0,
                padding_mode="zeros"):
    block, blocks = _SPECS[arch]
    return ResNet(block, blocks, num_classes=num_classes, pool=pool, lpf=lpf,
                  num_down=num_down, padding_mode=padding_mode)
