# vision-tracking-hailo-demo

树莓派 + Hailo‑8L 单目目标跟踪 Demo

## Demo 演示

![Demo 演示](demo/1.gif)

原视频（含音频）：[demo/1.mp4](demo/1.mp4)

# 1. 项目结构

- `hef-convert/`：WSL 离线脚本，ONNX 量化编译为 Hailo-8L HEF
- `raspberry-tracking/`：树莓派 C++ 工程，HailoRT 推理、目标检测、卡尔曼跟踪、后处理（DFL解码、NMS）

## 整体链路

YOLOv8n 导出 ONNX → WSL 量化标定编译得到 HEF → 树莓派加载 HEF 推理 → 目标检测 + 卡尔曼滤波跟踪预测

图中三种标记的含义：

- **绿色框**：当前帧 YOLOv8n 的检测结果；
- **黄色圆点**：静止为图像中心，移动的为卡尔曼滤波输出的当前目标中心；
- **红色曲线**：最近 10 帧的卡尔曼中心轨迹。

检测有结果时，用检测框中心对卡尔曼滤波做更新；漏检时不更新，只做预测外推。为了便于展示，设置连续丢失超过 15 帧后，清空卡尔曼状态和轨迹，判定目标完全丢失。

# 2. 软件环境

| 环节 | 环境 |
| --- | --- |
| 模型转换 | WSL2 Ubuntu 22.04、Python 3.10、Hailo DFC 3.30.0 |
| 板端运行 | Raspberry Pi OS 64 位、HailoRT（hailo-all）、OpenCV 4.x、Eigen3、CMake 3.16+、C++17 |

板端安装依赖：

```bash
sudo apt update
sudo apt install -y cmake build-essential libopencv-dev libeigen3-dev hailo-all
```

确认 Hailo 设备识别正常：

```bash
hailortcli fw-control identify
```

# 3. YOLOv8n ONNX 转 HEF

Hailo 的 NPU 不能直接跑 ONNX，需要先用 Dataflow Compiler 做量化、优化和编译，产出 HEF。

## 3.1 准备文件

- 一个 YOLOv8n 的 ONNX，例如 `yolov8n_fp32.onnx`。可以用 Ultralytics 导出（`yolo export model=yolov8n.pt format=onnx imgsz=640 opset=11`），导出后确认输出节点名和脚本里的 `--end-node-names` 一致；
- 与部署场景接近的标定图片，放到 `calib_imgs/`。数量尽量多一点，脚本会做 letterbox、BGR2RGB 和轻量增强，默认每张原图增强 4 份；
- 安装 Hailo DFC 3.30.0 的 wheel，推荐单独建 conda/venv 虚拟环境；
- 安装脚本依赖：`numpy`、`opencv-python` 等。

## 3.2 一键转换

```bash
cd ~
source dfc_env/bin/activate
bash build_hef.sh
```

脚本实际做四件事：

1. `make_calib_npy.py`：生成单张标定的 npy；
2. `make_calib_set.py`：合并成 `calib_set.npy`（默认 256 张，640×640×3 float32）；
3. `hailo parser`：ONNX 转 HAR，并在检测头卷积处截断，得到 6 个输出；
4. `hailo optimize + hailo compiler`：量化、编译，输出 HEF。

核心命令如下，便于理解每一步在做什么：

```bash
# 1. 标定集
python make_calib_npy.py
python make_calib_set.py

# 2. ONNX -> HAR
hailo parser onnx yolov8n_fp32.onnx \
  --hw-arch hailo8l \
  --har-path build/yolov8n_raw.har \
  --end-node-names \
  /model.22/cv3.0/cv3.0.2/Conv \
  /model.22/cv3.1/cv3.1.2/Conv \
  /model.22/cv3.2/cv3.2.2/Conv \
  /model.22/cv2.0/cv2.0.2/Conv \
  /model.22/cv2.1/cv2.1.2/Conv \
  /model.22/cv2.2/cv2.2.2/Conv

# 3. 量化优化
hailo optimize build/yolov8n_raw.har \
  --hw-arch hailo8l \
  --model-script model_script.alls \
  --calib-set-path calib_set.npy \
  --output-har-path build/yolov8n_quantized.har

# 4. 编译 HEF
hailo compiler build/yolov8n_quantized.har \
  --hw-arch hailo8l \
  --output-dir build
```

`model_script.alls` 里配置了输入归一化，标定 npy 用 0~255 原始像素，因此主机端喂给 HEF 的输入是 UINT8，无需在 C++ 里再做 `/255`。

HEF 的输出是 6 个张量：

| 输出 | 形状 | 含义 |
| --- | --- | --- |
| `cls_80` / `cls_40` / `cls_20` | 80×80×80、40×40×80、20×20×80 | 三个尺度的分类 logits |
| `reg_80` / `reg_40` / `reg_20` | 80×80×64、40×40×64、20×20×64 | DFL 回归分支 |

这里的输出没有做 NMS，sigmoid、DFL 解码、置信度过滤和 NMS 都在 C++ 里完成。参考实现见 `hef-convert/hef_postprocess_reference.py`。

## 3.3 类别 ID 注意

仓库里 C++ 的默认模型是单类的苹果模型 `yolov8n_apple_v2.hef`，代码里：

```cpp
const int APPLE_CLS = 0;   // 单类模型，类别 0 是 apple
```

如果你用上面脚本转换的是官方 80 类 COCO YOLOv8n，苹果的类别 ID 是 47，需要把 `APPLE_CLS` 改成 47 再重新编译：

```cpp
const int APPLE_CLS = 47;  // COCO: 47 = apple
```

这两种情况一定要对应上，否则会出现“模型能跑但检测不到目标”或者把别的类别当苹果的情况。模型权重和 HEF 没有提交到仓库，需要自己转换。

# 4. 检测和跟踪流程

## 4.1 预处理与检测

- 摄像头读取 640×480 MJPG 帧；
- 当前代码用 `cv::rotate(..., ROTATE_90_COUNTERCLOCKWISE)` 把横装相机画面转正，具体方向按自己的安装方式修改；
- 等比缩放加灰边 letterbox 到 640×640，BGR 转 RGB；
- HailoRT 以 UINT8 输入、FLOAT32 输出跑 HEF；
- 对每个尺度做 sigmoid、DFL 期望解码、反 letterbox 映射；
- 过滤非目标类别，按置信度阈值和 NMS 输出检测框。

## 4.2 卡尔曼滤波器

状态向量为 `[cx, cy, vx, vy]`，单位是像素和像素/秒，匀速模型：

$$
\begin{aligned}
x(k) &= A x(k-1) + w \\
z(k) &= H x(k) + v
\end{aligned}
$$

# 5. 关键参数

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 输入尺寸 | 640×640 | HEF 输入 |
| 置信度阈值 | `0.25` | `CONF_THRESH` |
| NMS 阈值 | `0.45` | `NMS_THRESH` |
| 目标类别 | `0`（单类苹果模型） | 80 类 COCO 用 `47` |
| 最大丢失帧数 | `15` | `MAX_LOST` |
| 过程噪声 | 100 px/s² | KFTracker 默认 `sigma` |
| 观测噪声 | 1.0 px | KFTracker 默认 `w` |
| 摄像头 | 640×480 MJPG@30 | `VideoCapture(0)` |

# 6. 后续扩展的方向

- 把双轴云台控制接进主循环，引入追踪目标；
- 加入检测框与 KF 的 IoU 关联，避免多目标场景下跟错；
- 结合 IMU / 云台角度做像素到角度的变换，实现云台闭环。
