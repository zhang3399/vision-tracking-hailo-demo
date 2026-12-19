\# vision-tracking-hailo-demo

树莓派 + Hailo‑8L 单目目标跟踪 Demo

YOLOv8n 检测 + 卡尔曼滤波状态预测，包含模型离线编译 + 板端推理代码。



\## Demo 演示

<video src="./demo/1.mp4" width="640" controls></video>



\## 项目结构

\- `hef-convert/`：WSL 离线脚本，ONNX 量化编译为 Hailo-8L HEF

\- `raspberry-tracking/`：树莓派 C++ 工程，HailoRT 推理、目标检测、卡尔曼跟踪、后处理（DFL解码、NMS）



\## 整体链路

YOLOv8n 导出 ONNX → WSL 量化标定编译得到 HEF → 树莓派加载 HEF 推理 → 目标检测 + 卡尔曼滤波跟踪预测



\## 运行环境

\- 离线转换：WSL2 Ubuntu 22.04，DFC 3.30.0

\- 板端运行：Raspberry Pi + Hailo-8L HAT，C++ + HailoRT + OpenCV

