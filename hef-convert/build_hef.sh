#!/bin/bash
# ============================================================
# YOLOv8n ONNX -> Hailo-8L HEF 一键脚本
# 用法:  cd ~ && bash build_hef.sh
# 前置:  ~/yolov8n_fp32.onnx, ~/calib_imgs/*.jpg, ~/dfc_env, ~/model_script.alls
# ============================================================
set -e

HOME_DIR=/home/zhang3304
cd "$HOME_DIR"
# shellcheck disable=SC1091
source "$HOME_DIR/dfc_env/bin/activate"

ONNX=yolov8n_fp32.onnx
mkdir -p build

echo "########## 1/4 生成标定集 ##########"
python make_calib_npy.py          # NORMALIZE=False -> 0-255
python make_calib_set.py          # -> calib_set.npy (256,640,640,3)

echo "########## 2/4 parse ONNX -> HAR ##########"
hailo parser onnx "$ONNX" \
  --hw-arch hailo8l \
  --har-path "$HOME_DIR/build/yolov8n_raw.har" \
  --end-node-names \
    /model.22/cv3.0/cv3.0.2/Conv \
    /model.22/cv3.1/cv3.1.2/Conv \
    /model.22/cv3.2/cv3.2.2/Conv \
    /model.22/cv2.0/cv2.0.2/Conv \
    /model.22/cv2.1/cv2.1.2/Conv \
    /model.22/cv2.2/cv2.2.2/Conv

echo "########## 3/4 量化优化 ##########"
hailo optimize "$HOME_DIR/build/yolov8n_raw.har" \
  --hw-arch hailo8l \
  --model-script "$HOME_DIR/model_script.alls" \
  --calib-set-path "$HOME_DIR/calib_set.npy" \
  --output-har-path "$HOME_DIR/build/yolov8n_quantized.har"

echo "########## 4/4 编译 HEF ##########"
hailo compiler "$HOME_DIR/build/yolov8n_quantized.har" \
  --hw-arch hailo8l \
  --output-dir "$HOME_DIR/build"

HEF="$HOME_DIR/build/yolov8n_fp32.hef"
if [ ! -f "$HEF" ]; then
  echo "!! 没有找到 $HEF"; exit 1
fi
cp "$HEF" "$HOME_DIR/yolov8n_hailo8l.hef"
echo
echo "########## 完成 ##########"
ls -lh "$HOME_DIR/yolov8n_hailo8l.hef"
echo "输入: 1x640x640x3 uint8 (NHWC)"
echo "输出: cls80/cls40/cls20 (80ch) + reg80/reg40/reg20 (64ch)"
