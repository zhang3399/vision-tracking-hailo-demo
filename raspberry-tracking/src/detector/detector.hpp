#ifndef DETECTOR_HPP
#define DETECTOR_HPP

#include <algorithm>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <cmath>

using namespace std;
const int   DFL_BINS    = 16;   // 每个方向0~15bin  
const float CONF_THRESH = 0.25f;
const float NMS_THRESH  = 0.45f;

// const int   APPLE_CLS   = 47; 

const int APPLE_CLS = 0;

static inline float dfl_expect(const float* p)
{
    float mx = p[0];
    for(int i = 1; i< DFL_BINS; i++) mx = max(p[i], mx);
    float sum = 0.f, acc = 0.f;
    for (int i = 0; i < DFL_BINS; i++)
    {
        float e = std::exp(p[i] - mx);
        sum += e;
        acc += e * (float)i; 
    }
    return acc/sum;
}

static inline float sigmoid(float x)
{
    return 1.f/(1 + std::exp(-x));
}


struct DetectResult{
    cv::Rect box;
    float score;
    int clsId;
};

vector<DetectResult> decode_yolo(const vector<cv::Mat>& outputs,
                                 float pad_x, float pad_y, float r,
                                 int img_w, int img_h
);


#endif