import torch
import torch.nn as nn
import torch.fft
from torchsummary import summary
from torchvision.ops import DeformConv2d

class SpectrumAdapter(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(SpectrumAdapter, self).__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        # offset 分支：3x3 卷积核需要预测 2*3*3=18 个偏移量
        self.offset_conv = nn.Conv2d(input_channels, 18, kernel_size=3, padding=1)
        # 可变形卷积层：保持尺寸不变
        self.deform_conv = DeformConv2d(input_channels, output_channels, kernel_size=3, padding=1)

    def forward(self, x, prompt_tokens=None):
        # 如果没有提供 prompt_tokens，则构造一个默认的 (1, input_channels) 张量
        if prompt_tokens is None:
            prompt_tokens = torch.ones(1, self.input_channels, device=x.device)

        # 将输入图像转换到频域
        x_complex = torch.fft.fft2(x)
        x_complex = torch.fft.fftshift(x_complex)
        
        # 获取幅度和相位
        magnitude = torch.abs(x_complex)
        phase = torch.angle(x_complex)
        
        # 使用 prompt_tokens 动态调整频域特征
        # 这里扩展 prompt_tokens 以便与幅度相乘
        lighten_factors = prompt_tokens.unsqueeze(2).unsqueeze(3)
        freq_adjustment = magnitude * lighten_factors

        # 重构频域特征并转换回空间域
        x_complex = freq_adjustment * torch.exp(1j * phase)
        x_reconstructed = torch.fft.ifftshift(x_complex)
        x_reconstructed = torch.fft.ifft2(x_reconstructed)
        x_out = torch.abs(x_reconstructed)
        
        # 通过 offset 分支预测偏移量，再用可变形卷积处理
        offset = self.offset_conv(x_out)
        x_out = self.deform_conv(x_out, offset)
        
        return x_out

def test_spectrum_adapter():
    batch_size = 1
    input_channels = 256
    output_channels = 256
    height, width = 64, 64

    adapter = SpectrumAdapter(input_channels=input_channels, output_channels=output_channels)
    # 这里 torchsummary 只传入 x，forward 内部会自动构造默认的 prompt_tokens
    summary(adapter, input_size=(256, 64, 64), batch_size=1, device='cpu')
    
    # 测试数据
    x = torch.randn(batch_size, input_channels, height, width)
    output = adapter(x)
    
    expected_output_shape = (batch_size, output_channels, height, width)
    assert output.shape == expected_output_shape, f"Expected shape {expected_output_shape}, but got {output.shape}"
    print(f"Test passed. Output shape: {output.shape}")

if __name__ == "__main__":
    test_spectrum_adapter()
