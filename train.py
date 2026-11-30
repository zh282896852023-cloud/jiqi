
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch import nn
from torch.optim import Adam

from dataset import LyftSegDataset
from models.unet import UNet


# =========================
# 1. 基础配置
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 13

ROOT = Path(__file__).resolve().parent
SAVE_DIR = ROOT / "checkpoints"
SAVE_DIR.mkdir(exist_ok=True)


# =========================
# 2. 加载数据集
# =========================

train_dataset = LyftSegDataset("train")
val_dataset = LyftSegDataset("val")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# =========================
# 3. 初始化模型
# =========================

model = UNet(num_classes=NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("使用设备：", DEVICE)

if torch.cuda.is_available():
    print("GPU型号：", torch.cuda.get_device_name(0))

print("训练集数量：", len(train_dataset))
print("验证集数量：", len(val_dataset))


# =========================
# 4. 正式训练
# =========================

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    # ---- 训练阶段 ----
    model.train()
    train_loss = 0.0

    for images, masks in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # ---- 验证阶段 ----
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, masks)

            val_loss += loss.item()

    val_loss /= len(val_loader)


    # ---- 输出结果 ----
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )


    # ---- 保存最佳模型 ----
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss
            },
            SAVE_DIR / "best_unet.pth"
        )

        print("最佳模型已保存！")


print("\n模型训练完成！")
print("最佳验证损失：", best_val_loss)
print("模型保存位置：", SAVE_DIR / "best_unet.pth")
