# ONNX → Hailo-8L HEF 转换流程

环境：WSL2 Ubuntu 22.04，DFC 3.30.0，Python3.10，目标芯片 Hailo-8L



## 目录说明

- `build_hef.sh`：处理脚本

- `calib_imgs/`：标定原图

- `calib_npy/`：预处理后的单图 npy

- `make_calib_npy.py`：图片 letterbox + BGR2RGB + 增强，输出 npy

- `make_calib_set.py`：合并为 DFC 要求的单份 calib_set.npy

- `hef_postprocess_reference.py`：6 分支输出的 numpy 后处理参考



## 前置依赖

1. 自行下载安装 `hailo_dataflow_compiler-3.30.0-py3-none-linux_x86_64.whl`

2. 安装其余 python 依赖

```bash

pip install -r requirements.txt

```

---



## 一键脚本

准备好导出好的 YOLOv8n onnx 模型

```bash

cd ~ && source dfc_env/bin/activate && bash build_hef.sh

```

`build_hef.sh` 内容见同目录文件，依次执行：生成标定集 → 解析 → 优化 → 编译 → 打印产物。





