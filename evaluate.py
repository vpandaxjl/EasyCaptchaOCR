import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ================= 1. 基础配置 =================
CONFIG = {
    "test_dir": "./tests",  # 测试图片文件夹
    "model_path": "captcha_model_v2.pth",
    "char_set": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "captcha_len": 4,
    "img_height": 60,
    "img_width": 160
}

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CHAR_SET_LEN = len(CONFIG["char_set"])
idx_to_char = {i: char for i, char in enumerate(CONFIG["char_set"])}


# ================= 2. 模型结构 (必须一致) =================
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


# ================= 3. 批量评估逻辑 =================
def evaluate():
    # 1. 加载模型
    model = CaptchaCNN().to(DEVICE)
    if not os.path.exists(CONFIG["model_path"]):
        print(f"错误: 找不到模型文件 {CONFIG['model_path']}")
        return
    model.load_state_dict(torch.load(CONFIG["model_path"], map_location=DEVICE))
    model.eval()

    # 2. 预处理
    transform = transforms.Compose([
        transforms.Resize((CONFIG["img_height"], CONFIG["img_width"])),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 3. 遍历图片
    test_files = [f for f in os.listdir(CONFIG["test_dir"]) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not test_files:
        print(f"在 {CONFIG['test_dir']} 中未找到图片。")
        return

    correct_count = 0
    total_count = len(test_files)
    allresults = []

    print(f"正在评估 {total_count} 张图片...")

    with torch.no_grad():
        for filename in tqdm(test_files):
            # 获取真实标签 (去掉后缀)
            real_label = filename.split('.')[0]

            # 加载并预测
            img_path = os.path.join(CONFIG["test_dir"], filename)
            image = Image.open(img_path).convert('L')
            img_tensor = transform(image).unsqueeze(0).to(DEVICE)

            output = model(img_tensor).view(CONFIG["captcha_len"], CHAR_SET_LEN)
            preds = torch.argmax(output, dim=1)
            pred_label = "".join([idx_to_char[p.item()] for p in preds])

            # 比对
            allresults.append((filename, real_label, pred_label))

    # 4. 输出结果
    accuracy = (correct_count / total_count) * 100
    print("\n" + "=" * 30)
    print(f"测试完成!")
    print(f"总样本数: {total_count}")
    print(f"识别正确: {correct_count}")
    print(f"准确率: {accuracy:.2f}%")
    print("=" * 30)

    print("\n部分错误案例 (前10个):")
    for file, real, pred in allresults[:10]:
        print(f"文件名: {file} | 真实: {real} | 预测: {pred}")


if __name__ == "__main__":
    evaluate()