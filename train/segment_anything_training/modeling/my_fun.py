import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F

def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class My_Conv(nn.Module):
    def __init__(self, c1, c2, s=1, p=None, g=1, act=True):
        super().__init__()
        # Local 部分的卷积，分别使用 3x3 和 5x5 的卷积核
        self.conv_3x3_local = nn.Conv2d(c1 // 2, c2 // 2, 3, s, autopad(3, p), groups=g, bias=False)
        self.conv_5x5_local = nn.Conv2d(c1 // 2, c2 // 2, 5, s, autopad(5, p), groups=g, bias=False)

        # Global 部分的可变形卷积，分别使用 3x3 和 5x5 的卷积核
        self.deconv_3x3_global = torchvision.ops.DeformConv2d(
            in_channels=c1 // 2, out_channels=c2 // 2, kernel_size=3, stride=s, padding=autopad(3, p)
        )
        self.deconv_5x5_global = torchvision.ops.DeformConv2d(
            in_channels=c1 // 2, out_channels=c2 // 2, kernel_size=5, stride=s, padding=autopad(5, p)
        )

        # 定义 offset
        self.conv_offset_3x3 = nn.Conv2d(c1 // 2, 3 * 3 * 3, 3, padding=autopad(3, p))
        self.conv_offset_5x5 = nn.Conv2d(c1 // 2, 3 * 5 * 5, 5, padding=autopad(5, p))

        # Batch Normalization 和 激活函数
        self.bn = nn.BatchNorm2d(c2 // 2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x_local, x_global):
        # 执行 Local 卷积
        x_3x3_local = self.conv_3x3_local(x_local)
        x_5x5_local = self.conv_5x5_local(x_local)
        #print(f'3*3_local is {x_3x3_local.shape},5*5_local is {x_5x5_local.shape}')
        # 执行 Global 卷积
        offset_3x3, _ = torch.split(self.conv_offset_3x3(x_global), [2 * 3 * 3, 3 * 3], dim=1)
        offset_5x5, _ = torch.split(self.conv_offset_5x5(x_global), [2 * 5 * 5, 5 * 5], dim=1)

        x_3x3_global = self.deconv_3x3_global(x_global, offset_3x3)
        x_5x5_global = self.deconv_5x5_global(x_global, offset_5x5)
        #print(f'3*3_global is {x_3x3_global.shape},5*5_global is {x_5x5_global.shape}')
        # 分别将相同卷积核大小的 local 和 global 特征相加，并进行 batch norm 和 激活
        x_3x3_combined = self.act(self.bn(x_3x3_local + x_3x3_global))
        x_5x5_combined = self.act(self.bn(x_5x5_local + x_5x5_global))

        # 将 3x3 和 5x5 的结果拼接在一起
        x_combined = torch.cat([x_3x3_combined, x_5x5_combined], dim=1)

        return x_combined
def test_my_conv():
    # Define input dimensions
    batch_size = 1
    c1 = 64  # Input channels
    c2 = 32  # Output channels
    height, width = 256, 256

    # Create dummy inputs
    early_layer = torch.randn(batch_size, 32, height, width)  # [1, 32, 256, 256]
    final_layer = torch.randn(batch_size, 32, height, width)  # [1, 32, 256, 256]

    # Instantiate the My_Conv module
    my_conv = My_Conv(c1=c1, c2=c2, s=1, p=None, g=1, act=True)

    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    my_conv.to(device)
    early_layer = early_layer.to(device)
    final_layer = final_layer.to(device)

    # Forward pass
    output = my_conv(early_layer, final_layer)

    # Print the shapes
    print(f"Output shape: {output.shape}")

if __name__ == "__main__":
    test_my_conv()
