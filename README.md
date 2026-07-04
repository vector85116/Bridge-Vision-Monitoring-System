# Bridge Vision Monitoring System

面向桥梁预制梁吊装场景的多机位视觉监测与定位辅助系统。项目基于 PyQt5、OpenCV 与 YOLO 模型，将上方、前方、左侧、右侧视角统一到一个桌面端界面中，用于辅助识别吊装目标位置、计算偏移方向、记录现场图像，并为吊装对齐和安全复核提供可视化参考。

## 项目亮点

- **多机位协同监测**：支持上方、前方、左侧、右侧四类视角，并可适配 4CH 采集盒的四分屏输入。
- **智能目标识别**：集成 `best.pt` YOLO 权重，优先进行深度学习检测；在模型不可用或置信度不足时，可结合 OpenCV 轮廓、阈值、边缘等传统视觉方法兜底。
- **吊装对齐辅助**：根据当前目标中心与目标位置，输出横向/纵向移动方向，并通过进度条显示对齐程度。
- **现场复核能力**：支持打开图片、视频和摄像头输入，支持抓拍、录像、回放，便于保存实验过程和结果。
- **工程化界面**：提供浅色/深色主题、全屏显示、状态提示、手动目标框选、标定与测距等功能，适合课堂展示和后续科研迭代。

## 技术栈

- Python 3.8+
- PyQt5：桌面端交互界面
- OpenCV：图像处理、视频读取、轮廓检测、标注绘制
- NumPy：矩阵与数值计算
- Ultralytics YOLO：目标检测模型推理
- PyTorch：YOLO 推理后端

## 项目结构

```text
.
|-- main_app_qt5.py          # 主程序入口与业务流程
|-- ui_modern_qt.py          # PyQt5 界面布局
|-- detect_top.py            # 上方视角检测逻辑
|-- detect_front.py          # 前方视角检测逻辑
|-- detect_left.py           # 左侧视角检测逻辑
|-- detect_right.py          # 右侧视角检测逻辑
|-- bar_gap_detector.py      # 横杆/间隙测量辅助逻辑
|-- best.pt                  # YOLO 模型权重
|-- camera_roles.example.json # 相机角色配置示例
|-- *.qss                    # 界面主题样式
|-- LIST.md                  # 主程序行号索引说明
|-- requirements.txt         # Python 依赖
`-- README.md                # 项目说明
```

程序运行时会自动使用或创建 `snapshots/`、`recordings/` 等目录保存抓拍和录像结果，这些运行产物不会提交到 GitHub。

## 快速运行

1. 克隆仓库并进入目录：

   ```bash
   git clone https://github.com/vector85116/Bridge-Vision-Monitoring-System.git
   cd Bridge-Vision-Monitoring-System
   ```

2. 创建并激活虚拟环境：

   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

   macOS 或 Linux 可使用：

   ```bash
   source .venv/bin/activate
   ```

3. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

4. 运行程序：

   ```bash
   python main_app_qt5.py
   ```

如果本机没有摄像头，也可以通过界面中的“打开图片”或“打开视频”功能验证检测、标注、抓拍和回放流程。

## 相机角色配置

项目使用 `camera_roles.json` 记录现场设备与视角角色的对应关系。该文件属于本地硬件配置，不提交到仓库。首次使用时可以复制示例文件：

```powershell
Copy-Item camera_roles.example.json camera_roles.json
```

示例配置如下：

```json
{
  "top": 1,
  "front": 1,
  "left": 1,
  "right": 1
}
```

当四个角色配置为同一个摄像头编号时，程序会按 4CH 采集盒的四分屏输入进行切分：上方、前方、左侧、右侧分别对应不同画面区域。若使用多个独立 USB 摄像头，可将各角色改为实际摄像头编号。

## 当前功能

- 摄像头、图片、视频输入
- 四机位拼接显示与主画面切换
- YOLO 检测与 OpenCV 兜底检测
- 目标中心点、目标框、轮廓与移动建议可视化
- 手动目标框选、标定、测距
- 前后净空/间隙辅助测量
- 抓拍、录像、回放
- 深色/浅色主题切换与全屏显示

## 展示重点

这个项目不是简单调用模型做单帧识别，而是围绕真实吊装场景做了完整流程设计：从多视角输入、目标识别、偏移量判断，到现场记录和复核展示，形成了一个可运行、可演示、可继续扩展的视觉监测原型。后续可继续加入更稳定的数据集训练、相机标定、真实尺度恢复、多人协同标注和报警策略。
