# import cv2
# import numpy as np
# import os

# img_dir = "./calib_imgs"
# out_dir = "./calib_npy"
# os.makedirs(out_dir, exist_ok=True)

# # YOLOv8 预处理：resize 640x640，归一化 /255
# for fname in os.listdir(img_dir):
#     if not fname.endswith((".jpg", ".jpeg", ".png")):
#         continue
#     img = cv2.imread(os.path.join(img_dir, fname))
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = cv2.resize(img, (640,640))
#     img = img.astype(np.float32) / 255.0
#     # 转 (H,W,C)
#     np.save(os.path.join(out_dir, fname.replace(".jpg", ".npy")), img)

# print(f"Done, npy saved to {out_dir}")



import cv2
import numpy as np
import os
import random

# ================= 配置 =================
IMG_DIR   = "./calib_imgs"
OUT_DIR   = "./calib_npy"
IN_SIZE   = 640
PAD_VALUE = 114          # letterbox 灰边，与 C++ 推理保持一致
# 是否做 /255 归一化。
#   True  -> 与你现在 C++ (1/255) 的预处理一致，calib.alls 里【不要】再加 normalization
#   False -> npy 存 0-255 原始像素，calib.alls 里【必须】加 normalization([0,0,0],[255,255,255])
NORMALIZE = False
AUG_PER_IMG = 4          # 每张原图增强出的额外副本数量（不含原图），0 表示不增强
# =======================================


def letterbox(img, size=IN_SIZE, color=(PAD_VALUE, PAD_VALUE, PAD_VALUE)):
    """等比缩放 + 居中灰边填充，与 C++ 推理预处理一致。"""
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas


def light_augment(img):
    """轻增强：只做不改变语义分布的操作，模拟真实光照/距离/抖动。"""
    h, w = img.shape[:2]
    out = img

    # 1. 亮度 / 对比度扰动
    alpha = random.uniform(0.85, 1.15)   # 对比度
    beta = random.uniform(-20, 20)       # 亮度
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 2. 轻微缩放 + 平移（模拟距离/机位变化），保持画布尺寸
    scale = random.uniform(0.9, 1.1)
    tx = random.uniform(-0.05, 0.05) * w
    ty = random.uniform(-0.05, 0.05) * h
    M = np.float32([[scale, 0, tx], [0, scale, ty]])
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # 3. 水平翻转
    if random.random() < 0.5:
        out = cv2.flip(out, 1)

    # 4. 轻微高斯噪声（模拟摄像头噪点）
    if random.random() < 0.5:
        noise = np.random.normal(0, 4, out.shape).astype(np.int16)
        out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 5. 轻微 JPEG 压缩伪影（模拟摄像头编码）
    if random.random() < 0.3:
        q = random.randint(70, 90)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(exts)]
    if not files:
        print(f"[ERROR] {IMG_DIR} 里没有找到图片")
        return

    total = 0
    img_stats = []

    for fname in files:
        stem = os.path.splitext(fname)[0]
        img = cv2.imread(os.path.join(IMG_DIR, fname))
        if img is None:
            print(f"[WARN] 读取失败，跳过: {fname}")
            continue

        # 原图
        variants = [img] + [light_augment(img) for _ in range(AUG_PER_IMG)]

        for i, v in enumerate(variants):
            lb = letterbox(v)
            rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)

            if NORMALIZE:
                arr = rgb.astype(np.float32) / 255.0
            else:
                arr = rgb.astype(np.float32)  # 0-255

            suffix = "" if i == 0 else f"_aug{i}"
            out_path = os.path.join(OUT_DIR, f"{stem}{suffix}.npy")
            np.save(out_path, arr)  # (H, W, C)
            img_stats.append((arr.min(), arr.max(), arr.mean()))
            total += 1

    # ===== 打印校验信息 =====
    stats = np.array(img_stats)
    print(f"Done! 原图 {len(files)} 张, 增强 x{AUG_PER_IMG}, 共生成 {total} 个 npy -> {OUT_DIR}")
    print(f"归一化(NORMALIZE) = {NORMALIZE}  (若为 True, calib.alls 不要再加 normalization)")
    print(f"数值范围: min={stats[:,0].min():.4f}, max={stats[:,1].max():.4f}, "
          f"mean={stats[:,2].mean():.4f}")
    if NORMALIZE and stats[:,1].max() <= 1.001:
        print("[OK] 数值在 [0,1]，符合 /255 归一化预期")
    elif (not NORMALIZE) and stats[:,1].max() > 1.5:
        print("[OK] 数值在 [0,255]，请在 calib.alls 加: "
              "normalization1 = normalization([0.0,0.0,0.0],[255.0,255.0,255.0])")
    else:
        print("[WARN] 数值范围异常，请检查图片是否损坏")

    print(f"[提示] 当前 {total} 张；推荐 >= 512 张。不够可调大 AUG_PER_IMG 或补拍。")


if __name__ == "__main__":
    main()
