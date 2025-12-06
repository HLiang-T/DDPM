import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.optim import Adam
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF


# ===================== 1. 正弦位置编码模块 =====================
class SinusoidalPositionEmbeddings(nn.Module):
    """
    将时间步t编码为特征向量，让模型知道当前在哪个扩散时间步
    使用正弦和余弦函数的不同频率来编码位置信息
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        """
        Args:
            time: 时间步t, shape: (batch_size, 1)
        Returns:
            位置编码, shape: (batch_size, dim)
        """
        device = time.device
        half_dim = self.dim // 2

        # 计算编码的除数：10000^(2i/dim)
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)

        # 时间步t与编码除数相乘
        embeddings = time[:, None] * embeddings[None, :]

        # 应用正弦和余弦函数
        embeddings = torch.cat((torch.sin(embeddings), torch.cos(embeddings)), dim=-1)

        return embeddings


# ===================== 2. 基础残差块模块 =====================
class ResidualBlock(nn.Module):
    """
    基础的残差块，包含组归一化、卷积和激活函数
    残差连接有助于梯度流动和深层网络训练
    """

    def __init__(self, in_channels, out_channels, time_emb_dim=None):
        super().__init__()

        # 第一个卷积层
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),  # 组归一化，对batch size不敏感
            nn.SiLU(),  # SiLU激活函数(Swish)
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

        # 时间步嵌入的线性层（如果提供）
        if time_emb_dim is not None:
            self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        else:
            self.time_mlp = None

        # 第二个卷积层
        self.conv2 = nn.Sequential(nn.GroupNorm(8, out_channels), nn.SiLU(), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))

        # 残差连接：如果输入输出通道数不同，需要1x1卷积调整维度
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x, time_emb=None):
        """
        Args:
            x: 输入特征图
            time_emb: 时间步嵌入向量
        """
        # 主路径
        h = self.conv1(x)

        # 如果提供了时间步嵌入，将其加到特征图上
        if self.time_mlp is not None and time_emb is not None:
            # 将时间嵌入通过MLP并调整形状以匹配特征图
            time_emb = self.time_mlp(time_emb)
            time_emb = time_emb[:, :, None, None]  # (B,C) -> (B,C,1,1)
            h = h + time_emb

        # 第二个卷积层
        h = self.conv2(h)

        # 残差连接
        return h + self.residual_conv(x)


# ===================== 3. 自注意力模块 =====================
class SelfAttention(nn.Module):
    """
    自注意力机制，让模型能够关注图像中不同位置的关系
    这对于生成结构合理的图像非常重要
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        # 查询、键、值的投影层
        self.to_qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.to_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: 输入特征图, shape: (B, C, H, W)
        """
        b, c, h, w = x.shape

        # 生成查询、键、值
        qkv = self.to_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)  # 每个都是(B, C, H, W)

        # 重塑为注意力计算需要的形状
        q = q.view(b, c, h * w).permute(0, 2, 1)  # (B, HW, C)
        k = k.view(b, c, h * w)  # (B, C, HW)
        v = v.view(b, c, h * w).permute(0, 2, 1)  # (B, HW, C)

        # 计算注意力分数
        attention = torch.bmm(q, k) * (c**-0.5)  # (B, HW, HW)
        attention = F.softmax(attention, dim=-1)

        # 应用注意力到值上
        out = torch.bmm(attention, v)  # (B, HW, C)
        out = out.permute(0, 2, 1).view(b, c, h, w)  # 恢复形状

        return self.to_out(out)


# ===================== 4. UNet编码器-解码器模块 =====================
class UNet(nn.Module):
    """
    DDPM的核心网络：UNet
    包含下采样（编码器）和上采样（解码器）路径，以及跳跃连接
    """

    def __init__(self, image_channels=1, hidden_dims=[64, 128, 256, 512], time_emb_dim=256):
        super().__init__()

        # 时间步嵌入网络
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim), nn.SiLU(), nn.Linear(time_emb_dim, time_emb_dim)
        )

        # 初始卷积层
        self.initial_conv = nn.Conv2d(image_channels, hidden_dims[0], kernel_size=3, padding=1)

        # 下采样路径（编码器）
        self.down_blocks = nn.ModuleList()
        self.down_attentions = nn.ModuleList()

        in_channels = hidden_dims[0]
        for i, out_channels in enumerate(hidden_dims[1:]):
            self.down_blocks.append(ResidualBlock(in_channels, out_channels, time_emb_dim))
            self.down_attentions.append(SelfAttention(out_channels))
            in_channels = out_channels

        # 中间层（瓶颈层）
        self.mid_block1 = ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim)
        self.mid_attention = SelfAttention(hidden_dims[-1])
        self.mid_block2 = ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim)

        # 上采样路径（解码器）
        self.up_blocks = nn.ModuleList()
        self.up_attentions = nn.ModuleList()

        # 反转隐藏维度用于上采样
        reversed_dims = list(reversed(hidden_dims))
        in_channels = reversed_dims[0]

        for i, out_channels in enumerate(reversed_dims[1:]):
            # 上采样中，输入是跳跃连接+下采样特征，所以通道数加倍
            self.up_blocks.append(ResidualBlock(in_channels + reversed_dims[i], out_channels, time_emb_dim))
            self.up_attentions.append(SelfAttention(out_channels))
            in_channels = out_channels

        # 最终输出层
        self.final_conv = nn.Sequential(nn.GroupNorm(8, hidden_dims[0]), nn.SiLU(), nn.Conv2d(hidden_dims[0], image_channels, kernel_size=3, padding=1))

        # 下采样和上采样
        self.downsample = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(self, x, time):
        """
        Args:
            x: 噪声图像, shape: (B, C, H, W)
            time: 时间步, shape: (B, 1)
        Returns:
            预测的噪声, shape: (B, C, H, W)
        """
        # 时间步嵌入
        t_emb = self.time_mlp(time)

        # 初始卷积
        x = self.initial_conv(x)

        # 保存跳跃连接的特征
        skip_connections = [x]

        # 下采样路径
        for down_block, attention in zip(self.down_blocks, self.down_attentions):
            x = down_block(x, t_emb)
            x = attention(x)
            skip_connections.append(x)
            x = self.downsample(x)

        # 中间层
        x = self.mid_block1(x, t_emb)
        x = self.mid_attention(x)
        x = self.mid_block2(x, t_emb)

        # 上采样路径
        for up_block, attention in zip(self.up_blocks, self.up_attentions):
            x = self.upsample(x)

            # 跳跃连接：拼接下采样路径的特征
            skip = skip_connections.pop()

            # 修复：确保x和skip的尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                # 调整x的尺寸以匹配skip
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)

            # 拼接通道维度
            x = torch.cat([x, skip], dim=1)

            x = up_block(x, t_emb)
            x = attention(x)

        # 最终输出
        return self.final_conv(x)


# ===================== 5. 扩散过程模块 =====================
class DiffusionProcess:
    """
    处理扩散过程的前向加噪和反向去噪
    包含噪声调度、采样等核心功能
    """

    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.timesteps = timesteps
        self.device = device

        # 线性beta调度
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)

        # 计算alpha相关参数
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # 用于计算的系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # 后验方差计算
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def extract(self, a, t, x_shape):
        """
        从张量a中根据索引t提取对应的值
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散过程：在时间步t对图像加噪
        x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, denoise_model, x_start, t, noise=None, loss_type="l1"):
        """
        计算损失：预测的噪声与真实噪声之间的差距
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        # 前向加噪
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        # 模型预测噪声
        predicted_noise = denoise_model(x_noisy, t)

        # 计算损失
        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()

        return loss

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        """
        单步去噪采样：根据模型预测从x_t生成x_{t-1}
        """
        betas_t = self.extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = self.extract(self.sqrt_recip_alphas, t, x.shape)

        # 使用模型预测噪声和去噪
        model_mean = sqrt_recip_alphas_t * (x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t)

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, shape, timesteps=None):
        """
        完整的反向扩散过程：从纯噪声生成图像
        """
        if timesteps is None:
            timesteps = self.timesteps

        batch_size = shape[0]
        device = next(model.parameters()).device

        # 从随机噪声开始
        img = torch.randn(shape, device=device)
        imgs = []

        # 逐步去噪
        for i in tqdm(reversed(range(0, timesteps)), desc="Sampling", total=timesteps):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, t, i)
            imgs.append(img.cpu())

        return imgs
