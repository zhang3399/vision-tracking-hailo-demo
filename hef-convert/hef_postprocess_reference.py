#!/usr/bin/env python3
"""
HEF 原始 6 输出 -> 检测框 的参考后处理（numpy，无依赖）。

HEF 的 6 个输出（NHWC，float32）顺序与尺寸：
    0: cls_80  (1, 80, 80, 80)   分类 logits（未过 sigmoid）
    1: cls_40  (1, 40, 40, 80)
    2: cls_20  (1, 20, 20, 80)
    3: reg_80  (1, 80, 80, 64)    DFL 距离，16 个 bin × (l,t,r,b)
    4: reg_40  (1, 40, 40, 64)
    5: reg_20  (1, 20, 20, 64)
注意：输出是"未做 NMS 的原始卷积输出"，所以 host 端必须自己做
      sigmoid -> DFL 解码 -> 置信度过滤 -> NMS。
"""
import numpy as np

STRIDES = [8, 16, 32]
REG_MAX = 16
CONF_TH = 0.25
IOU_TH = 0.45


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dfl_decode(reg, stride):
    """reg: (h,w,64) -> (h,w,4) 的 (l,t,r,b)，单位为像素"""
    h, w, _ = reg.shape
    r = reg.reshape(h, w, 4, REG_MAX)
    r = r - r.max(axis=-1, keepdims=True)
    e = np.exp(r)
    p = e / e.sum(axis=-1, keepdims=True)
    dist = (p * np.arange(REG_MAX, dtype=np.float32)).sum(axis=-1)  # (h,w,4)
    return dist * stride


def decode_level(cls, reg, stride):
    """单尺度解码，返回 (n,6) = x1,y1,x2,y2,score,cls_id"""
    h, w, nc = cls.shape
    d = dfl_decode(reg, stride)                       # (h,w,4)
    ax = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    ay = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    x1 = (ax - d[..., 0]) * stride
    y1 = (ay - d[..., 1]) * stride
    x2 = (ax + d[..., 2]) * stride
    y2 = (ay + d[..., 3]) * stride

    scores = sigmoid(cls).reshape(-1, nc)             # (h*w, nc)
    boxes = np.stack([x1.ravel(), y1.ravel(), x2.ravel(), y2.ravel()], axis=1)

    cls_ids = scores.argmax(axis=1)
    conf = scores[np.arange(len(scores)), cls_ids]
    keep = conf > CONF_TH
    if not keep.any():
        return np.zeros((0, 6), dtype=np.float32)
    return np.concatenate(
        [boxes[keep], conf[keep, None], cls_ids[keep, None].astype(np.float32)], axis=1
    )


def nms(boxes, scores, iou_th):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_th]
    return np.array(keep, dtype=np.int64)


def postprocess(outputs):
    """outputs: HEF 的 6 个输出数组，按上面顺序。返回 (n,6)"""
    cls_outs = outputs[0:3]
    reg_outs = outputs[3:6]
    dets = [
        decode_level(np.asarray(c)[0], np.asarray(r)[0], s)
        for c, r, s in zip(cls_outs, reg_outs, STRIDES)
    ]
    dets = np.concatenate(dets, axis=0)
    if len(dets) == 0:
        return dets
    out = []
    for cid in np.unique(dets[:, 5]).astype(int):
        m = dets[:, 5] == cid
        d = dets[m]
        k = nms(d[:, :4], d[:, 4], IOU_TH)
        out.append(d[k])
    return np.concatenate(out, axis=0)


if __name__ == "__main__":
    # 自测：随机输入跑一遍形状
    rng = np.random.default_rng(0)
    outs = []
    for nc_ch, (h, w) in zip([80, 80, 80], [(80, 80), (40, 40), (20, 20)]):
        outs.append(rng.normal(size=(1, h, w, nc_ch)).astype(np.float32))
    for ch, (h, w) in zip([64, 64, 64], [(80, 80), (40, 40), (20, 20)]):
        outs.append(rng.normal(size=(1, h, w, ch)).astype(np.float32))
    det = postprocess(outs)
    print("检测框数量:", len(det), "形状:", det.shape)
