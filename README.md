# EasyCaptchaOCR - 验证码识别模型（PyTorch）

一个基于 CNN 的简单高效验证码识别训练项目，适用于固定长度、单行、无复杂干扰线的数字+字母验证码。

## 项目简介

本项目使用 PyTorch 实现了一个验证码识别模型，支持：

- 固定长度验证码（默认4位）
- 数字 + 大小写字母（可自定义字符集）
- 数据增强（轻微旋转、亮度/对比度扰动）
- 训练/验证分离
- 学习率调度
- 模型保存

模型结构为经典 CNN + 全连接层，训练速度快，在 4000 张标注图片上通常 30~50 epoch 即可达到 95%+ 准确率。

已测试：

![jeecgboot](https://notepic-1254052750.cos.ap-shanghai.myqcloud.com/jeecgboot.jpeg)

![ruoyi](https://notepic-1254052750.cos.ap-shanghai.myqcloud.com/ruoyi.jpg)

## 目录结构

```
EasyCaptchaOCR/
├── images/                  # 训练图片存放目录
│   ├── abCd.png
│   ├── 1aB2.jpg
│   └── ...
├── main.py                  # 本文件：完整训练代码
├── evaluate.py              # 推理代码
├── captcha_model_v2.pth     # 训练完成后生成的模型权重（自动保存）
├── requirements.txt         # 依赖列表
└── README.md                # 本说明文档
```

**图片命名规则**：文件名（不含后缀）即为验证码标签，例如 `Ab3d.png` 的标签就是 "Ab3d"。

## 环境要求

- Python >= 3.8
- PyTorch（支持 CPU / CUDA / MPS）
- torchvision
- Pillow
- tqdm

## 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容：

```txt
torch>=2.0.0
torchvision
Pillow
tqdm
```

## 配置修改

所有超参数集中在代码开头的 `CONFIG` 字典中，可根据实际需求修改：

```python
CONFIG = {
    "image_dir": "./images",                    # 图片文件夹路径
    "char_set": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",  # 字符集按需调整
    "captcha_len": 4,                           # 验证码长度
    "img_height": 60,
    "img_width": 160,
    "batch_size": 64,
    "epochs": 50,
    "lr": 0.001,
    "save_path": "captcha_model_v2.pth"         # 模型保存路径
}
```

- 如需识别纯数字验证码，可改为 `"char_set": "0123456789"`
- 图片尺寸不一致时，模型会自动 Resize 到指定宽高

## 训练

确保 `images/` 目录下已放入至少几千张标注好的验证码图片（推荐 8000~20000 张）。

```bash
python main.py
```

## 推理

 `tests/` 目录下放验证码图片

```bash
python evaluate.py
```

## 调用模型登陆请求

```bash
python httprequest.py
```

