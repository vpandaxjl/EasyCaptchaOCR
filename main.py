import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ================= 1. 配置参数 =================
CONFIG = {
    "image_dir": "./images",  # 确保这里有10000张图
    "char_set": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", #这里按需调整
    "captcha_len": 4,
    "img_height": 60,
    "img_width": 160,
    "batch_size": 64,  # 数据量大，可以适当调大 Batch Size
    "epochs": 50,  # 增加训练轮次
    "lr": 0.001,
    "save_path": "captcha_model_v2.pth"
}

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CHAR_SET_LEN = len(CONFIG["char_set"])
char_to_idx = {char: i for i, char in enumerate(CONFIG["char_set"])}
idx_to_char = {i: char for i, char in enumerate(CONFIG["char_set"])}


# ================= 2. 数据集与增强 =================
class CaptchaDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.list_images = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        return len(self.list_images)

    def __getitem__(self, idx):
        img_name = self.list_images[idx]
        label_str = img_name.split('.')[0]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert('L')
        if self.transform: image = self.transform(image)
        label = torch.zeros(CONFIG["captcha_len"], dtype=torch.long)
        for i, char in enumerate(label_str): label[i] = char_to_idx[char]
        return image, label


train_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_height"], CONFIG["img_width"])),
    transforms.RandomRotation(2),  # 随机旋转±2度，增加泛化能力
    transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 随机亮度对比度
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

val_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_height"], CONFIG["img_width"])),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ================= 3. 模型结构 =================
class CaptchaCNN(nn.Module):
    def __init__(self):
        super(CaptchaCNN, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(256 * 10 * 3, 1024), nn.Dropout(0.5), nn.ReLU(),
            nn.Linear(1024, CONFIG["captcha_len"] * CHAR_SET_LEN)
        )

    def forward(self, x):
        x = self.layer(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ================= 4. 训练流程 =================
def train():
    full_dataset = CaptchaDataset(CONFIG["image_dir"], transform=train_transform)
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_db, val_db = random_split(full_dataset, [train_size, val_size])

    # 注意：验证集不应使用 RandomRotation 增强
    val_db.dataset.transform = val_transform

    train_loader = DataLoader(train_db, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_db, batch_size=CONFIG["batch_size"], shuffle=False)

    model = CaptchaCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])

    # 学习率调度器：每 15 个 epoch 将学习率乘以 0.1
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    print(f"数据量: {len(full_dataset)}, 训练集: {train_size}, 验证集: {val_size}")

    for epoch in range(CONFIG["epochs"]):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{CONFIG['epochs']}")
        loss_val = 0

        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images).view(-1, CHAR_SET_LEN)
            loss = criterion(outputs, labels.view(-1))
            loss.backward()
            optimizer.step()
            loss_val = loss.item()
            pbar.set_postfix({"loss": f"{loss_val:.4f}", "lr": optimizer.param_groups[0]['lr']})

        scheduler.step()  # 更新学习率

        # 验证
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images).view(-1, CONFIG["captcha_len"], CHAR_SET_LEN)
                preds = torch.argmax(outputs, dim=2)
                correct += (preds == labels).all(dim=1).sum().item()

        print(f"-> Val Accuracy: {100 * correct / val_size:.2f}%")

    torch.save(model.state_dict(), CONFIG["save_path"])
    print(f"训练完成，模型保存至 {CONFIG['save_path']}")


if __name__ == "__main__":
    train()