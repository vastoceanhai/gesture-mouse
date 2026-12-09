# 基于轻量目标检测与时序防误触的实时手势鼠标

《深度学习实践》进阶题。通过摄像头定位手部、识别姿势，再将手势转换为 Windows 鼠标事件。三份模型权重和默认部署配置随仓库提供。

## 启动

使用 Windows 和 Python 3.10 或更新版本。在仓库目录运行以下命令。程序会自动选择 CUDA 或 CPU。

    python -m pip install -r requirements.txt
    python demo.py

程序默认进入练习模式。按 T 切换到 Windows 桌面控制，按 Esc 退出。默认摄像头无法取图时，可运行 python demo.py --camera 1。也可以双击 Run-GestureMouse.cmd 启动带本地录制选项的界面。

| 手势 | 操作 |
| --- | --- |
| 张掌 | 在镜像画面右半边移动光标，或恢复控制 |
| 竖拇指 | 左键单击 |
| OK | 右键单击 |
| 伸食指和小指 | 左键双击 |
| 握拳上下移动 | 同方向滚动 |
| V 手势 | 暂停 |

## 训练与评估

在单独的仓库副本内运行以下命令，可根据公开数据重新训练各阶段模型。推理 Demo 可以直接使用随附权重。

    python download.py
    python prepare.py
    python train.py --epochs 20 --batch 40
    python crop_data.py --epochs 12 --batch 192
    python train_locator.py --epochs 7 --batch 56
    python train_hand_presence.py --epochs 56

对随附六手势权重运行留出人员的静态图片评估时，先运行 download.py，再运行以下命令。

    python evaluate_actions.py --split test --allow-test --static-only --config results/extended/presence_deployment.json

报告使用的四手势对照记录见 results/final/test_comparison.json，手部核验对照见 results/hand_presence/comparison.json。其他控制专项记录位于 results 目录。

## 来源

- 图像与标注来自 [HaGRID](https://github.com/hukenovs/hagrid) 的 [384p 子集](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)，数据卡许可为 CC BY-SA 4.0。项目按受试者重新划分并处理图像和标注。
- 骨干及 ImageNet 初始化使用 [torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)，预测头在本项目中实现，NMS 与 GIoU 调用 torchvision 接口。[OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 用于离线选取脸部样本。
- 开发中使用 Codex 辅助编写和调试了部分控制、识别、演示及测试代码。
