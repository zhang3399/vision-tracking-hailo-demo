#include "detector.hpp"
#include <iostream>
#include <cmath>

vector<DetectResult> decode_yolo(const vector<cv::Mat>& outputs,
                                  float pad_x, float pad_y, float r,
                                  int img_w, int img_h)
{
    vector<cv::Rect> boxes;
    vector<float> scores;
    vector<int> cls_ids;

    const std::vector<int> strides = {8, 16, 32};
    const std::vector<int> grid_sizes = {80, 40, 20};

    for (int branch = 0; branch < 3; ++branch)
    {
        int H = grid_sizes[branch];
        int stride = strides[branch];
        const cv::Mat* cls_mat = nullptr;
        const cv::Mat* reg_mat = nullptr;

        for (const auto& m : outputs)
        {
            if (m.rows != H) continue;
            // if (m.channels() == 80) cls_mat = &m;
            // else if (m.channels() == 64) reg_mat = &m;
            if (m.channels() == 64) reg_mat = &m;
            else                    cls_mat = &m;   // 分类分支：旧 80ch / 新 1ch 都认
        }
        if (!cls_mat || !reg_mat)
        {
            std::cerr << "[ERR] grid " << H << " missing cls/reg\n";
            continue;
        }

        int W = cls_mat->cols;
        int num_cls = cls_mat->channels();

        for (int y = 0; y < H; ++y)
        {
            const float* cp_row = cls_mat->ptr<float>(y);
            const float* rp_row = reg_mat->ptr<float>(y);
            for (int x = 0; x < W; ++x)
            {
                const float* cp = cp_row + x * num_cls;
                float best_score = 0.f;
                int best_cls = 0;
                for (int c = 0; c < num_cls; ++c)
                {
                    float sc = sigmoid(cp[c]);
                    if (sc > best_score)
                    {
                        best_score = sc;
                        best_cls = c;
                    }
                }
                if (best_score < CONF_THRESH) continue;
                if (best_cls != APPLE_CLS) continue;

                const float* rp = rp_row + x * 64;
                float l  = dfl_expect(rp + 0 * DFL_BINS);
                float t  = dfl_expect(rp + 1 * DFL_BINS);
                float rr = dfl_expect(rp + 2 * DFL_BINS);
                float b  = dfl_expect(rp + 3 * DFL_BINS);

                // 标准 DFL 框（在 640 输入图坐标系）
                float x0 = (x + 0.5f) * stride;
                float y0 = (y + 0.5f) * stride;
                float x1f = x0 - l * stride;
                float y1f = y0 - t * stride;
                float x2f = x0 + rr * stride;
                float y2f = y0 + b * stride;

                // 反 letterbox 映射回原图
                x1f = (x1f - pad_x) / r;
                y1f = (y1f - pad_y) / r;
                x2f = (x2f - pad_x) / r;
                y2f = (y2f - pad_y) / r;

                x1f = std::max(0.f, x1f);
                y1f = std::max(0.f, y1f);
                x2f = std::min((float)(img_w - 1), x2f);
                y2f = std::min((float)(img_h - 1), y2f);
                if (x2f <= x1f || y2f <= y1f) continue;

                boxes.emplace_back(cv::Rect(
                    cvRound(x1f), cvRound(y1f),
                    cvRound(x2f - x1f), cvRound(y2f - y1f)
                ));
                scores.push_back(best_score);
                cls_ids.push_back(best_cls);
            }
        }
    }

    vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, CONF_THRESH, NMS_THRESH, keep);
    vector<DetectResult> res;
    res.reserve(keep.size());
    for (int k : keep)
    {
        res.push_back({boxes[k], scores[k], cls_ids[k]});
    }
    return res;
}
