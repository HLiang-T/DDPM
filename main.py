import os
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
from torch.utils.data import Subset
from pathlib import Path
import json
from datetime import datetime

# ===================== 解决OpenMP冲突 =====================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ===================== 路径配置 =====================
dirPath = Path(__file__).parent
CHECKPOINT_DIR = dirPath / "checkpoints"
BEST_MODEL_DIR = dirPath / "best_models"
RESULTS_DIR = dirPath / "results"
DATASET_PATH = "D:/DataSet/mnist"

# 创建必要的目录
for dir_path in [CHECKPOINT_DIR, BEST_MODEL_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ===================== 1. 模型定义（从DDPM.py导入）=====================
# 假设DDPM.py在相同目录下
from DDPM import UNet, DiffusionProcess

# ===================== 2. 工具函数 =====================


def save_checkpoint(model, optimizer, epoch, loss, checkpoint_dir=CHECKPOINT_DIR):
    """
    保存训练检查点
    """
    checkpoint_path = checkpoint_dir / f"ddpm_checkpoint_epoch_{epoch}.pth"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "timestamp": datetime.now().isoformat(),
        },
        checkpoint_path,
    )
    print(f"Checkpoint saved: {checkpoint_path}")

    # 保存训练信息
    info_path = checkpoint_dir / "training_info.json"
    info = {"last_epoch": epoch, "last_loss": loss, "last_checkpoint": checkpoint_path.name, "last_updated": datetime.now().isoformat()}
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)


def load_checkpoint(model, optimizer, checkpoint_path):
    """
    从检查点恢复训练
    """
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return model, optimizer, 0, float("inf")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]

    print(f"Checkpoint loaded: {checkpoint_path}")
    print(f"Resuming from epoch {epoch}, loss: {loss:.4f}")
    return model, optimizer, epoch, loss


def save_best_model(model, optimizer, epoch, current_loss, best_loss, model_dir=BEST_MODEL_DIR):
    """
    保存最佳模型
    """
    if current_loss < best_loss:
        best_model_path = model_dir / f"ddpm_best_model_epoch_{epoch}_loss_{current_loss:.4f}.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": current_loss,
                "timestamp": datetime.now().isoformat(),
            },
            best_model_path,
        )
        print(f"New best model saved: {best_model_path} (Loss: {current_loss:.4f})")
        return current_loss
    return best_loss


def plot_training_history(losses, save_path=RESULTS_DIR):
    """
    绘制训练历史
    """
    plt.figure(figsize=(12, 4))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(losses, label="Training Loss")
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 滑动平均损失
    plt.subplot(1, 2, 2)
    window_size = max(3, len(losses) // 10)
    if len(losses) >= window_size:
        smoothed = np.convolve(losses, np.ones(window_size) / window_size, mode="valid")
        plt.plot(range(window_size - 1, len(losses)), smoothed, "r-", label=f"Smoothed (window={window_size})")
    plt.plot(losses, "b-", alpha=0.3, label="Original")
    plt.title("Smoothed Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    history_path = save_path / "training_history.png"
    plt.savefig(history_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 保存损失数据
    loss_data = {"epochs": list(range(1, len(losses) + 1)), "losses": losses}
    loss_path = save_path / "losses.json"
    with open(loss_path, "w") as f:
        json.dump(loss_data, f, indent=2)


# ===================== 3. 训练函数 =====================


def train_ddpm(model, diffusion, dataloader, optimizer, epochs, device, resume_training=False, checkpoint_dir=CHECKPOINT_DIR, save_every=10, sample_every=10):
    """
    训练DDPM模型，支持从检查点恢复训练
    """
    model.train()
    losses = []
    start_epoch = 0
    best_loss = float("inf")

    # 如果要从检查点恢复训练
    if resume_training:
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
        if checkpoint_files:
            # 找到最新的检查点
            latest_checkpoint = sorted(checkpoint_files)[-1]
            checkpoint_path = checkpoint_dir / latest_checkpoint
            model, optimizer, start_epoch, best_loss = load_checkpoint(model, optimizer, checkpoint_path)
            print(f"Resuming training from epoch {start_epoch}")

    # 训练循环
    for epoch in range(start_epoch, epochs):
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch_idx, (images, _) in enumerate(progress_bar):
            images = images.to(device)
            batch_size = images.shape[0]

            # 随机采样时间步
            t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()

            # 计算损失
            optimizer.zero_grad()
            loss = diffusion.p_losses(model, images, t, loss_type="huber")
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")

        # 定期保存检查点
        if (epoch + 1) % save_every == 0:
            save_checkpoint(model, optimizer, epoch + 1, avg_loss)

        # 保存最佳模型
        best_loss = save_best_model(model, optimizer, epoch + 1, avg_loss, best_loss)

    return losses


# ===================== 4. 生成函数 =====================


@torch.no_grad()
def generate_and_show_images(model, diffusion, device="cuda", num_images=24, rows=4, cols=6, save_path=None):
    """
    生成图像并以网格形式展示，不保存单个图像

    Args:
        model: 训练好的模型
        diffusion: 扩散过程实例
        device: 设备
        num_images: 生成图像数量
        rows: 网格行数
        cols: 网格列数
        save_path: 可选，如果提供则保存完整网格图像
    """
    model.eval()

    # 确保生成数量匹配网格大小
    num_images = min(num_images, rows * cols)
    print(f"Generating {num_images} images ({rows}×{cols} grid)...")

    # 生成样本
    sample_shape = (num_images, 1, 28, 28)  # MNIST图像尺寸
    samples = diffusion.p_sample_loop(model, sample_shape)

    # 获取最终生成的图像
    if isinstance(samples, list):
        final_images = samples[-1]
    else:
        final_images = samples

    # 处理图像：反归一化
    final_images = final_images.cpu()
    final_images = (final_images * 0.5) + 0.5  # 从[-1, 1]恢复到[0, 1]

    # 创建图像网格
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    fig.suptitle(f"Generated MNIST Images ({rows}×{cols})", fontsize=16)

    # 显示每个图像
    for i in range(num_images):
        row = i // cols
        col = i % cols

        if rows == 1:
            ax = axes[col]
        elif cols == 1:
            ax = axes[row]
        else:
            ax = axes[row, col]

        img = final_images[i].squeeze()  # 去除通道维度
        ax.imshow(img, cmap="gray")
        ax.axis("off")

    # 隐藏多余的子图
    for i in range(num_images, rows * cols):
        row = i // cols
        col = i % cols

        if rows == 1:
            ax = axes[col]
        elif cols == 1:
            ax = axes[row]
        else:
            ax = axes[row, col]

        ax.axis("off")

    plt.tight_layout()

    # 如果提供了保存路径，保存整个网格
    if save_path is not None:
        if isinstance(save_path, str):
            save_path = Path(save_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_file = save_path / f"generated_grid_{timestamp}.png"
        plt.savefig(save_file, dpi=150, bbox_inches="tight")
        print(f"Grid image saved: {save_file}")

    plt.show()

    model.train()
    return final_images


@torch.no_grad()
def load_and_generate(checkpoint_path, device="cuda", num_images=24, rows=4, cols=6):
    """
    加载预训练模型并生成图像

    Args:
        checkpoint_path: 检查点文件路径
        device: 设备
        num_images: 生成图像数量
        rows: 网格行数
        cols: 网格列数
    """
    # 初始化模型
    model = UNet(image_channels=1, hidden_dims=[64, 128, 256, 512]).to(device)
    diffusion = DiffusionProcess(timesteps=1000, device=device)

    # 加载检查点
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Model loaded from {checkpoint_path}")
    if "loss" in checkpoint:
        print(f"Model loss: {checkpoint['loss']:.4f}")
    if "epoch" in checkpoint:
        print(f"Model epoch: {checkpoint['epoch']}")

    # 生成图像
    images = generate_and_show_images(model, diffusion, device, num_images, rows, cols, RESULTS_DIR)
    return images


# ===================== 5. 训练主函数 =====================


def main_train():
    """
    主训练函数
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 打印CUDA信息
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # 超参数
    timesteps = 1000
    batch_size = 64
    learning_rate = 1e-4
    epochs = 50
    resume_training = False  # 设置为True可以从检查点恢复训练

    # 加载数据
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])  # MNIST单通道

    # 完整数据集
    full_dataset = torchvision.datasets.MNIST(DATASET_PATH, train=True, download=True, transform=transform)

    # 为了快速测试，可以使用子集
    use_subset = False  # 设置为True使用子集进行快速测试
    if use_subset:
        subset_size = 1000
        subset_indices = list(range(subset_size))
        dataset = Subset(full_dataset, subset_indices)
        print(f"Using subset of {subset_size} samples")
    else:
        dataset = full_dataset
        print(f"Using full dataset of {len(dataset)} samples")

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True if torch.cuda.is_available() else False)

    # 初始化模型和扩散过程
    model = UNet(image_channels=1, hidden_dims=[64, 128, 256, 512]).to(device)
    diffusion = DiffusionProcess(timesteps=timesteps, device=device)

    # 优化器
    optimizer = Adam(model.parameters(), lr=learning_rate)

    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # 训练模型
    print("\n" + "=" * 50)
    print("Starting Training...")
    print("=" * 50)

    losses = train_ddpm(
        model,
        diffusion,
        dataloader,
        optimizer,
        epochs,
        device,
        resume_training,
        save_every=5,  # 每5个epoch保存一次
        sample_every=10,  # 每10个epoch生成一次样本（如果需要）
    )

    # 绘制损失曲线
    plot_training_history(losses, save_path=RESULTS_DIR)

    # 训练结束后生成一次样本
    print("\nGenerating final samples after training...")
    generate_and_show_images(model, diffusion, device, num_images=24, rows=4, cols=6, save_path=RESULTS_DIR)

    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Checkpoints saved in: {CHECKPOINT_DIR}")
    print(f"Best models saved in: {BEST_MODEL_DIR}")
    print(f"Results saved in: {RESULTS_DIR}")
    print("=" * 50)


# ===================== 6. 生成主函数 =====================


def main_generate(checkpoint_path=None):
    """
    主生成函数

    Args:
        checkpoint_path: 可选，指定检查点路径。如果为None，则使用最新检查点
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if checkpoint_path is None:
        # 查找最新的检查点
        checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pth")]
        if not checkpoint_files:
            print("No checkpoints found. Please train a model first.")
            return

        # 找到最新的检查点（按时间排序）
        checkpoint_files.sort(key=lambda x: os.path.getctime(CHECKPOINT_DIR / x))
        checkpoint_path = CHECKPOINT_DIR / checkpoint_files[-1]

    print(f"Loading model from: {checkpoint_path}")

    # 生成图像
    images = load_and_generate(checkpoint_path=checkpoint_path, device=device, num_images=24, rows=4, cols=6)

    return images


# ===================== 7. 脚本执行 =====================

if __name__ == "__main__":
    # 只训练
    main_train()

    # 只生成
    main_generate()

    print("\nProgram completed successfully!")
