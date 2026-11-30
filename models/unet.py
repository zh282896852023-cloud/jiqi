
import torch
import torch.nn as nn
import torch.nn.functional as F


# 两层卷积模块
class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# U-Net 网络
class UNet(nn.Module):

    def __init__(self, num_classes=13):
        super().__init__()

        # 编码器
        self.inc = DoubleConv(3, 32)

        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(32, 64)
        )

        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(64, 128)
        )

        self.down3 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(128, 256)
        )

        self.down4 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(256, 512)
        )

        # 解码器
        self.up1 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.conv1 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.conv2 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.conv3 = DoubleConv(128, 64)

        self.up4 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.conv4 = DoubleConv(64, 32)

        # 输出13个类别
        self.outc = nn.Conv2d(32, num_classes, 1)

    def decode(self, x, skip, up, conv):

        x = up(x)

        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x,
                size=skip.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat([skip, x], dim=1)

        return conv(x)

    def forward(self, x):

        # 编码
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # 解码
        x = self.decode(x5, x4, self.up1, self.conv1)
        x = self.decode(x, x3, self.up2, self.conv2)
        x = self.decode(x, x2, self.up3, self.conv3)
        x = self.decode(x, x1, self.up4, self.conv4)

        return self.outc(x)


# 模型测试
if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet(num_classes=13).to(device)
    model.eval()

    test_input = torch.randn(
        1, 3, 384, 512
    ).to(device)

    with torch.no_grad():
        output = model(test_input)

    print("GPU设备：", device)
    print("输入形状：", test_input.shape)
    print("输出形状：", output.shape)
    print("模型参数量：",
          sum(p.numel() for p in model.parameters()))

    print("U-Net模型测试成功！")
