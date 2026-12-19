#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <opencv2/opencv.hpp>
#include <hailo/hailort.hpp>
#include <Eigen/Dense>

#include "detector/detector.hpp"
#include "tracker/kf_tracker.hpp"
#include "camera/cam_model.hpp"

using namespace std;
using namespace cv;
using namespace hailort;

std::vector<cv::Point> trackPoints;

// ================= 卡尔曼参数=================
constexpr int   MAX_LOST  = 15;

constexpr float kPi = 3.14159265358979323846f;
static inline double to_ms(cv::int64_t d) { return d * 1000.0 / cv::getTickFrequency(); }
static inline float clampf(float v, float lo, float hi) { return max(lo, min(hi, v)); }

static volatile sig_atomic_t g_stop = 0;
static void onSignal(int) { g_stop = 1; }

int main(int argc, char** argv)
{
    signal(SIGINT,  onSignal);
    signal(SIGTERM, onSignal);

    int IN_SIZE = 640;
    string hef_path = (argc > 1) ? argv[1] : "../models/yolov8n_apple_v2.hef";

    // ========= 1. Hailo 初始化 =========
    auto vdevice = VDevice::create();
    if (!vdevice) { cerr << "VDevice::create failed" << endl; return -1; }

    auto hef = Hef::create(hef_path);
    if (!hef) { cerr << "Hef::create failed: " << hef_path << endl; return -1; }

    auto network_groups = vdevice.value()->configure(*hef);
    if (!network_groups) { cerr << "configure failed" << endl; return -1; }
    if (network_groups.value().empty()) { cerr << "no network group" << endl; return -1; }
    auto ng = network_groups.value()[0];

    auto in_infos  = ng->get_input_vstream_infos();
    auto out_infos = ng->get_output_vstream_infos();
    if (!in_infos)  { cerr << "get_input_vstream_infos failed"  << endl; return -1; }
    if (!out_infos) { cerr << "get_output_vstream_infos failed" << endl; return -1; }

    cout << "==== Input ====" << endl;
    for (auto& i : in_infos.value()) {
        cout << " name=" << i.name
             << " h=" << i.shape.height
             << " w=" << i.shape.width
             << " c=" << i.shape.features << endl;
        IN_SIZE = i.shape.height;
    }
    cout << "==== Outputs (" << out_infos.value().size() << ") ====" << endl;
    for (size_t i = 0; i < out_infos.value().size(); ++i) {
        auto& o = out_infos.value()[i];
        cout << " [" << i << "] name=" << o.name
             << " h=" << o.shape.height
             << " w=" << o.shape.width
             << " c=" << o.shape.features << endl;
    }

    // ========= 2. vstream：输入 UINT8，输出 FLOAT32 =========
    auto in_params = ng->make_input_vstream_params(
        false, HAILO_FORMAT_TYPE_UINT8,
        HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
    auto out_params = ng->make_output_vstream_params(
        false, HAILO_FORMAT_TYPE_FLOAT32,
        HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
    if (!in_params)  { cerr << "make_input_vstream_params failed"  << endl; return -1; }
    if (!out_params) { cerr << "make_output_vstream_params failed" << endl; return -1; }

    auto in_streams_exp  = VStreamsBuilder::create_input_vstreams (*ng, in_params.value());
    auto out_streams_exp = VStreamsBuilder::create_output_vstreams(*ng, out_params.value());
    if (!in_streams_exp)  { cerr << "create_input_vstreams failed"  << endl; return -1; }
    if (!out_streams_exp) { cerr << "create_output_vstreams failed" << endl; return -1; }

    auto& in_streams  = in_streams_exp.value();
    auto& out_streams = out_streams_exp.value();

    if (out_streams.size() != 6) {
        cerr << "ERROR: 输出流数量不是6！当前：" << out_streams.size() << endl;
        return -1;
    }

    struct OutBuf { size_t n_float; vector<float> data; };
    vector<OutBuf> out_bufs;
    for (auto& s : out_streams) {
        auto info = s.get_info();
        OutBuf ob;
        ob.n_float = (size_t)info.shape.height * info.shape.width * info.shape.features;
        ob.data.assign(ob.n_float, 0.f);
        out_bufs.push_back(std::move(ob));
    }

    // ========= 3. 摄像头 =========
    VideoCapture cap(0);
    if (!cap.isOpened()) { cerr << "camera open failed" << endl; return -1; }

    cap.set(CAP_PROP_FOURCC, VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);
    cap.set(CAP_PROP_BUFFERSIZE, 1);
    cout << "[camera] fps=" << cap.get(CAP_PROP_FPS)
         << " size=" << cap.get(CAP_PROP_FRAME_WIDTH) << "x" << cap.get(CAP_PROP_FRAME_HEIGHT)
         << endl;

    for (int i = 0; i < 5; ++i) { Mat tmp; cap.read(tmp); }

    // ========= 4. 像素域卡尔曼 =========
    KFTracker kf_px(0.1f);
    bool kf_px_ok = false;
    int lost = 0;

    Mat frame;
    double fps = 0.0;
    const float alpha_fps = 0.1f;
    int frame_idx = 0;
    double last_t = 0.0;

    const size_t in_elems = (size_t)IN_SIZE * IN_SIZE * 3;
    vector<uint8_t> in_data(in_elems);
    InputVStream& input_stream = in_streams[0];

    cout << "[init] mode = no-gimbal (pixel KF)" << endl;

    while (!g_stop) {
        cv::int64_t t0 = cv::getTickCount();

        if (!cap.read(frame) || frame.empty()) break;

        Mat upright;
        cv::rotate(frame, upright, ROTATE_90_COUNTERCLOCKWISE);

        cv::int64_t t1 = cv::getTickCount();

        const double now_t = (double)cv::getTickCount() / cv::getTickFrequency();
        float dt = (last_t > 0.0) ? (float)(now_t - last_t) : 0.1f;
        last_t = now_t;
        dt = clampf(dt, 0.02f, 0.2f);

        // ---------- 预处理 ----------
        float r = min((float)IN_SIZE / upright.cols, (float)IN_SIZE / upright.rows);
        int nw = cvRound(upright.cols * r);
        int nh = cvRound(upright.rows * r);
        Mat resized;
        resize(upright, resized, Size(nw, nh));

        Mat padded(IN_SIZE, IN_SIZE, CV_8UC3, Scalar(114, 114, 114));
        int pad_x = (IN_SIZE - nw) / 2;
        int pad_y = (IN_SIZE - nh) / 2;
        resized.copyTo(padded(Rect(pad_x, pad_y, nw, nh)));

        Mat rgb;
        cvtColor(padded, rgb, COLOR_BGR2RGB);
        memcpy(in_data.data(), rgb.data, in_elems);
        size_t in_bytes = in_elems;
        cv::int64_t t2 = cv::getTickCount();

        // ---------- 推理 ----------
        auto st = input_stream.write(MemoryView(in_data.data(), in_bytes));
        if (HAILO_SUCCESS != st) { cerr << "input write failed: " << st << endl; continue; }

        bool ok = true;
        for (size_t i = 0; i < out_streams.size(); ++i) {
            size_t out_bytes = out_bufs[i].n_float * sizeof(float);
            auto rs = out_streams[i].read(MemoryView(out_bufs[i].data.data(), out_bytes));
            if (HAILO_SUCCESS != rs) {
                cerr << "read output[" << i << "] failed: " << rs << endl;
                ok = false; break;
            }
        }
        cv::int64_t t3 = cv::getTickCount();
        if (!ok) continue;

        vector<Mat> out_mats;
        for (size_t i = 0; i < out_streams.size(); ++i) {
            auto info = out_streams[i].get_info();
            Mat m(info.shape.height, info.shape.width, CV_32FC(info.shape.features));
            memcpy(m.data, out_bufs[i].data.data(), out_bufs[i].n_float * sizeof(float));
            out_mats.push_back(m);
        }
        cv::int64_t t4 = cv::getTickCount();

        vector<DetectResult> dets =
            decode_yolo(out_mats, (float)pad_x, (float)pad_y, r, upright.cols, upright.rows);
        cv::int64_t t5 = cv::getTickCount();

        bool has_apple = false;
        DetectResult best{};
        float best_score = 0.f;
        for (auto& d : dets) {
            if (d.clsId == APPLE_CLS && d.score > best_score) {
                best_score = d.score;
                best = d;
                has_apple = true;
            }
        }

        // 卡尔曼更新
        if (has_apple) {
            const BBox det_bb
            { 
                (float)best.box.x, (float)best.box.y,
                (float)(best.box.x + best.box.width),
                (float)(best.box.y + best.box.height) 
            };
            if (!kf_px_ok) 
            {
                kf_px.init(det_bb);
                kf_px_ok = true;
            } else {
                kf_px.predict(dt);
                kf_px.update(det_bb);
            }
            lost = 0;
        } 
        else if (kf_px_ok)
        {
            kf_px.predict(dt);

            // 达到最大丢帧，清空预测
            if (++lost > MAX_LOST) {
                kf_px_ok = false;
                lost = 0;
                trackPoints.clear();
            }
        }

        // 绘制跟踪点 + 预测轨迹
        if (kf_px_ok) {
            float kcx, kcy;
            kf_px.getCenter(kcx, kcy);
            if(std::isfinite(kcx) && std::isfinite(kcy))
            {
                cv::Point pt(cvRound(kcx), cvRound(kcy));
                if(trackPoints.size() >= 10)
                    trackPoints.erase(trackPoints.begin());
                trackPoints.push_back(pt);

                circle(upright, pt, 6, Scalar(0, 255, 255), -1);
            }
        }

        if (trackPoints.size() >= 2)
        {
            cv::polylines(upright, trackPoints, false, cv::Scalar(0,0,255), 5);
        }

        if (has_apple) {
            rectangle(upright, best.box, Scalar(0, 255, 0), 2);
            putText(upright, "apple " + format("%.2f", best.score),
                    Point(best.box.x, max(14, best.box.y - 6)),
                    FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 255, 0), 2);
        }

        double time_sec = to_ms(cv::getTickCount() - t0) / 1000.0;
        double curr_fps = (time_sec > 0) ? 1.0 / time_sec : 0.0;
        fps = alpha_fps * curr_fps + (1 - alpha_fps) * fps;
        putText(upright, "FPS:" + format("%.1f", fps), Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);
        cv::int64_t t6 = cv::getTickCount();

        imshow("live", upright);
        if (waitKey(1) == 'q') break;
        cv::int64_t t7 = cv::getTickCount();

        if (frame_idx % 30 == 0) {
            cout << fixed << setprecision(2)
                 << "cap=" << to_ms(t1 - t0)
                 << " infer=" << to_ms(t3 - t2)
                 << " dec=" << to_ms(t5 - t4)
                 << " post=" << to_ms(t6 - t5)
                 << " show=" << to_ms(t7 - t6)
                 << " lost=" << lost << endl;
        }
        ++frame_idx;
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
