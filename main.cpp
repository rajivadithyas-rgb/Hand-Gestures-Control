#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#ifndef MODEL_DIR
#define MODEL_DIR "models"
#endif

static const double kPi = 3.14159265358979323846;

// NHWC float blob (these TFLite-derived models expect NHWC)
static cv::Mat toNHWC(const cv::Mat& img32) {
    cv::Mat c = img32.isContinuous() ? img32 : img32.clone();
    int sz[4] = {1, c.rows, c.cols, 3};
    cv::Mat blob(4, sz, CV_32F);
    std::memcpy(blob.ptr<float>(), c.ptr<float>(), c.total() * 3 * sizeof(float));
    return blob;
}

// ---------------------------------------------------------------- palm detector
struct Palm {
    float x1, y1, x2, y2;
    cv::Point2f lm[7];
    float score;
};

static std::vector<cv::Point2f> makeAnchors() {
    std::vector<cv::Point2f> a;
    a.reserve(2016);
    for (int y = 0; y < 24; ++y)           // stride 8: 24x24 cells, 2 anchors each
        for (int x = 0; x < 24; ++x)
            for (int k = 0; k < 2; ++k)
                a.emplace_back((x + 0.5f) / 24.f, (y + 0.5f) / 24.f);
    for (int y = 0; y < 12; ++y)           // stride 16: 12x12 cells, 6 anchors each
        for (int x = 0; x < 12; ++x)
            for (int k = 0; k < 6; ++k)
                a.emplace_back((x + 0.5f) / 12.f, (y + 0.5f) / 12.f);
    return a;
}

class PalmDetector {
public:
    explicit PalmDetector(const std::string& path, float thr = 0.6f)
        : thr_(thr), anchors_(makeAnchors()) {
        net_ = cv::dnn::readNet(path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    std::vector<Palm> detect(const cv::Mat& bgr, int maxHands = 2) {
        std::vector<Palm> result;
        const int S = 192;
        const int h = bgr.rows, w = bgr.cols;
        const float ratio = std::min(S / (float)h, S / (float)w);
        const int nh = (int)(h * ratio), nw = (int)(w * ratio);

        cv::Mat resized, padded;
        cv::resize(bgr, resized, cv::Size(nw, nh));
        const int padH = S - nh, padW = S - nw;
        const int left = padW / 2, top = padH / 2;
        cv::copyMakeBorder(resized, padded, top, padH - top, left, padW - left,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
        padded.convertTo(padded, CV_32FC3, 1.0 / 255.0);

        net_.setInput(toNHWC(padded));
        std::vector<cv::Mat> outs;
        net_.forward(outs, net_.getUnconnectedOutLayersNames());

        const cv::Mat *boxes = nullptr, *scores = nullptr;
        for (const auto& o : outs) {
            if (o.dims == 3 && o.size[2] == 18) boxes = &o;
            else if (o.dims == 3 && o.size[2] == 1) scores = &o;
        }
        if (!boxes || !scores) return result;
        const int N = boxes->size[1];
        if (N != (int)anchors_.size()) return result;

        const float* B = boxes->ptr<float>();
        const float* Sc = scores->ptr<float>();
        const float scale = (float)std::max(w, h);
        const float padX = (float)(int)(left / ratio), padY = (float)(int)(top / ratio);

        std::vector<Palm> cand;
        std::vector<cv::Rect2d> rects;
        std::vector<float> confs;
        for (int i = 0; i < N; ++i) {
            const float s = 1.f / (1.f + std::exp(-Sc[i]));
            if (s < thr_) continue;
            const float* b = B + i * 18;
            const cv::Point2f a = anchors_[i];
            const float cx = b[0] / S, cy = b[1] / S, bw = b[2] / S, bh = b[3] / S;
            Palm p;
            p.x1 = (cx - bw / 2 + a.x) * scale - padX;
            p.y1 = (cy - bh / 2 + a.y) * scale - padY;
            p.x2 = (cx + bw / 2 + a.x) * scale - padX;
            p.y2 = (cy + bh / 2 + a.y) * scale - padY;
            for (int j = 0; j < 7; ++j) {
                p.lm[j].x = (b[4 + 2 * j] / S + a.x) * scale - padX;
                p.lm[j].y = (b[5 + 2 * j] / S + a.y) * scale - padY;
            }
            p.score = s;
            cand.push_back(p);
            rects.emplace_back(p.x1, p.y1, p.x2 - p.x1, p.y2 - p.y1);
            confs.push_back(s);
        }
        if (cand.empty()) return result;

        std::vector<int> keep;
        cv::dnn::NMSBoxes(rects, confs, thr_, 0.3f, keep, 1.f, maxHands);
        for (int k : keep) result.push_back(cand[k]);
        return result;
    }

private:
    float thr_;
    std::vector<cv::Point2f> anchors_;
    cv::dnn::Net net_;
};

// ---------------------------------------------------------------- hand landmarks
class HandPose {
public:
    explicit HandPose(const std::string& path, float conf = 0.8f) : conf_(conf) {
        net_ = cv::dnn::readNet(path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    // Fills 21 landmarks in original-image pixel coordinates.
    bool infer(const cv::Mat& bgr, const Palm& palm, std::vector<cv::Point2f>& out) {
        // stage 1: big crop around the palm, so we can rotate the hand upright
        cv::Point tl1, br1, bias1;
        cv::Mat img = cropAndPad(bgr, {palm.x1, palm.y1}, {palm.x2, palm.y2}, true, tl1, br1, bias1);
        if (img.empty()) return false;
        cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
        const cv::Point2f padBias((float)bias1.x, (float)bias1.y);

        const cv::Point2f b0 = cv::Point2f(tl1) - padBias, b1 = cv::Point2f(br1) - padBias;
        const cv::Point2f center = (b0 + b1) * 0.5f;

        const cv::Point2f p0 = palm.lm[0] - padBias, p2 = palm.lm[2] - padBias;
        double rad = kPi / 2 - std::atan2(-(double)(p2.y - p0.y), (double)(p2.x - p0.x));
        rad -= 2 * kPi * std::floor((rad + kPi) / (2 * kPi));
        const double angle = rad * 180.0 / kPi;

        cv::Mat M = cv::getRotationMatrix2D(center, angle, 1.0);
        cv::Mat rotated;
        cv::warpAffine(img, rotated, M, img.size());

        // bounding box of the rotated palm landmarks
        cv::Point2f mn(1e9f, 1e9f), mx(-1e9f, -1e9f);
        for (int j = 0; j < 7; ++j) {
            const cv::Point2f q = palm.lm[j] - padBias;
            const float x = (float)(M.at<double>(0, 0) * q.x + M.at<double>(0, 1) * q.y + M.at<double>(0, 2));
            const float y = (float)(M.at<double>(1, 0) * q.x + M.at<double>(1, 1) * q.y + M.at<double>(1, 2));
            mn.x = std::min(mn.x, x); mn.y = std::min(mn.y, y);
            mx.x = std::max(mx.x, x); mx.y = std::max(mx.y, y);
        }

        // stage 2: tight crop on the upright hand
        cv::Point tl2, br2, bias2;
        cv::Mat crop = cropAndPad(rotated, mn, mx, false, tl2, br2, bias2);
        if (crop.empty()) return false;
        cv::Mat small;
        cv::resize(crop, small, cv::Size(224, 224), 0, 0, cv::INTER_AREA);
        small.convertTo(small, CV_32FC3, 1.0 / 255.0);

        net_.setInput(toNHWC(small));
        std::vector<cv::Mat> outs;
        net_.forward(outs, net_.getUnconnectedOutLayersNames());
        if (outs.size() < 2 || outs[0].total() < 63) return false;
        const float conf = outs[1].ptr<float>()[0];
        if (conf < conf_) return false;

        const float* L = outs[0].ptr<float>();
        const cv::Point2f whBox((float)(br2.x - tl2.x), (float)(br2.y - tl2.y));
        const float sf = std::max(whBox.x / 224.f, whBox.y / 224.f);
        const double ca = std::cos(angle * kPi / 180.0), sa = std::sin(angle * kPi / 180.0);

        // inverse of the stage-1 rotation, applied to the crop center
        const double cx = 0.5 * (tl2.x + br2.x), cy = 0.5 * (tl2.y + br2.y);
        const double m00 = M.at<double>(0, 0), m01 = M.at<double>(0, 1), m02 = M.at<double>(0, 2);
        const double m10 = M.at<double>(1, 0), m11 = M.at<double>(1, 1), m12 = M.at<double>(1, 2);
        const double it0 = -(m00 * m02 + m10 * m12), it1 = -(m01 * m02 + m11 * m12);
        const double ocx = m00 * cx + m10 * cy + it0;
        const double ocy = m01 * cx + m11 * cy + it1;

        out.resize(21);
        for (int i = 0; i < 21; ++i) {
            const double lx = (L[i * 3 + 0] - 112.0) * sf;
            const double ly = (L[i * 3 + 1] - 112.0) * sf;
            const double rx = lx * ca - ly * sa;
            const double ry = lx * sa + ly * ca;
            out[i] = cv::Point2f((float)(rx + ocx + padBias.x), (float)(ry + ocy + padBias.y));
        }
        return true;
    }

private:
    static cv::Mat cropAndPad(const cv::Mat& img, cv::Point2f p0, cv::Point2f p1, bool forRotation,
                              cv::Point& tl, cv::Point& br, cv::Point& bias) {
        const cv::Point2f shift = forRotation ? cv::Point2f(0.f, 0.f) : cv::Point2f(0.f, -0.4f);
        const float enlarge = forRotation ? 4.f : 3.f;
        cv::Point2f wh = p1 - p0;
        const cv::Point2f sv(shift.x * wh.x, shift.y * wh.y);
        p0 += sv; p1 += sv;
        const cv::Point2f c = (p0 + p1) * 0.5f;
        wh = p1 - p0;
        const cv::Point2f half = wh * (enlarge * 0.5f);
        int x1 = (int)(c.x - half.x), y1 = (int)(c.y - half.y);
        int x2 = (int)(c.x + half.x), y2 = (int)(c.y + half.y);
        x1 = std::clamp(x1, 0, img.cols); x2 = std::clamp(x2, 0, img.cols);
        y1 = std::clamp(y1, 0, img.rows); y2 = std::clamp(y2, 0, img.rows);
        if (x2 <= x1 || y2 <= y1) return cv::Mat();

        cv::Mat crop = img(cv::Rect(x1, y1, x2 - x1, y2 - y1));
        const int side = forRotation
            ? (int)std::sqrt((double)crop.rows * crop.rows + (double)crop.cols * crop.cols)
            : std::max(crop.rows, crop.cols);
        const int padH = side - crop.rows, padW = side - crop.cols;
        const int left = padW / 2, top = padH / 2;
        cv::Mat out;
        cv::copyMakeBorder(crop, out, top, padH - top, left, padW - left,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        tl = cv::Point(x1, y1);
        br = cv::Point(x2, y2);
        bias = cv::Point(x1 - left, y1 - top);
        return out;
    }

    float conf_;
    cv::dnn::Net net_;
};

// ---------------------------------------------------------------- finger logic
// Orientation-independent: a finger is "up" if its tip is farther from the wrist
// than its middle joint. Order: thumb, index, middle, ring, pinky.
static std::array<int, 5> fingersUp(const std::vector<cv::Point2f>& p) {
    auto d = [&](int a, int b) { return (float)cv::norm(p[a] - p[b]); };
    std::array<int, 5> f{};
    f[0] = d(4, 17) > d(3, 17) ? 1 : 0;  // thumb measured from the pinky base
    const int tips[4] = {8, 12, 16, 20}, pips[4] = {6, 10, 14, 18};
    for (int i = 0; i < 4; ++i) f[i + 1] = d(tips[i], 0) > d(pips[i], 0) ? 1 : 0;
    return f;
}

// ---------------------------------------------------------------- symbols
// The six-letter alphabet: O open palm, F fist, P peace, I point, C pinch, K ok sign
enum class Sym { None, O, F, P, I, C, K, Count };
static const char kLetter[] = {'?', 'O', 'F', 'P', 'I', 'C', 'K'};
static const char* kSymName[] = {"", "OPEN PALM", "FIST", "PEACE", "POINT", "PINCH", "OK SIGN"};

// Pinch tuning. Both numbers are relative to palm size (wrist to middle-finger base).
static const float kPinchDist = 0.30f;   // thumb tip to index tip must be closer than this
static const float kPinchReach = 1.05f;  // index tip must be farther from the wrist than this
                                         // (this is what tells a pinch from a fist)

static Sym classify(const std::array<int, 5>& f, const std::vector<cv::Point2f>& p,
                    float& pinchR, float& reach) {
    const float palm = (float)cv::norm(p[0] - p[9]);
    pinchR = reach = 0.f;
    if (palm < 1.f) return Sym::None;
    pinchR = (float)cv::norm(p[4] - p[8]) / palm;
    reach = (float)cv::norm(p[8] - p[0]) / palm;

    const bool pinch = pinchR < kPinchDist && reach > kPinchReach;
    const int upMRP = f[2] + f[3] + f[4];  // middle, ring, pinky
    if (pinch) {
        if (upMRP >= 2) return Sym::K;     // ok sign
        if (upMRP == 0) return Sym::C;     // pinch
        return Sym::None;                  // ambiguous: ignore
    }
    if (f[1] && f[2] && f[3] && f[4]) return Sym::O;
    if (f[1] && f[2] && !f[3] && !f[4]) return Sym::P;
    if (f[1] && !f[2] && !f[3] && !f[4]) return Sym::I;
    if (!f[1] && !f[2] && !f[3] && !f[4]) return Sym::F;
    return Sym::None;
}

// ---------------------------------------------------------------- sending input
static void sendWheel(int ticks) {
    INPUT in{};
    in.type = INPUT_MOUSE;
    in.mi.dwFlags = MOUSEEVENTF_WHEEL;
    in.mi.mouseData = static_cast<DWORD>(ticks * WHEEL_DELTA);  // positive = scroll up
    SendInput(1, &in, sizeof(INPUT));
}

static bool isExtendedKey(WORD vk) {
    switch (vk) {
        case VK_LEFT: case VK_RIGHT: case VK_UP: case VK_DOWN:
        case VK_PRIOR: case VK_NEXT: case VK_HOME: case VK_END:
        case VK_INSERT: case VK_DELETE: case VK_LWIN: case VK_RWIN:
            return true;
        default:
            return false;
    }
}

// press all keys in order, then release them in reverse
static void sendCombo(const std::vector<WORD>& keys) {
    std::vector<INPUT> in;
    for (WORD k : keys) {
        INPUT i{};
        i.type = INPUT_KEYBOARD;
        i.ki.wVk = k;
        if (isExtendedKey(k)) i.ki.dwFlags |= KEYEVENTF_EXTENDEDKEY;
        in.push_back(i);
    }
    for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        INPUT i{};
        i.type = INPUT_KEYBOARD;
        i.ki.wVk = *it;
        i.ki.dwFlags = KEYEVENTF_KEYUP;
        if (isExtendedKey(*it)) i.ki.dwFlags |= KEYEVENTF_EXTENDEDKEY;
        in.push_back(i);
    }
    SendInput((UINT)in.size(), in.data(), sizeof(INPUT));
}

// ---------------------------------------------------------------- sequence engine
// Arm:     hold OPEN PALM for 1 second.
// Disarm:  hold FIST for 1 second (starting from an empty sequence).
// Commands: 2-symbol sequences while armed (see the table below).
class SequenceEngine {
    using Clock = std::chrono::steady_clock;
    using TP = Clock::time_point;

public:
    SequenceEngine() {
        // key(sequence, name, keys): a combo that is only sent when live
        auto key = [this](const char* seq, const char* name, std::vector<WORD> keys) {
            table_[seq] = Act{name, [this, keys] { if (live_) sendCombo(keys); }};
        };
        // media
        key("PO", "Play / pause",     {VK_MEDIA_PLAY_PAUSE});
        key("PI", "Next track",       {VK_MEDIA_NEXT_TRACK});
        key("PF", "Previous track",   {VK_MEDIA_PREV_TRACK});
        key("PC", "Volume up",        {VK_VOLUME_UP});
        key("PK", "Volume down",      {VK_VOLUME_DOWN});
        // browser and windows
        key("CI", "Next tab",         {VK_CONTROL, VK_TAB});
        key("CF", "Previous tab",     {VK_CONTROL, VK_SHIFT, VK_TAB});
        key("CO", "Alt+Tab",          {VK_MENU, VK_TAB});
        key("CP", "Back",             {VK_MENU, VK_LEFT});
        key("CK", "Refresh",          {VK_F5});
        // system
        key("OK", "Show desktop",     {VK_LWIN, 'D'});
        key("OI", "Screenshot",       {VK_LWIN, VK_SHIFT, 'S'});
        key("OC", "Esc",              {VK_ESCAPE});
        table_["OP"] = Act{"Scroll mode", [this] {
            scrollMode_ = true;
            acc_ = 0.f;
        }};
        last_ = Clock::now();
    }
    SequenceEngine(const SequenceEngine&) = delete;
    SequenceEngine& operator=(const SequenceEngine&) = delete;

    bool armed() const { return armed_; }
    bool scrollMode() const { return scrollMode_; }
    int scrollDir() const { return scrollDir_; }
    Sym stable() const { return stable_; }
    float tokenProgress() const { return candProg_; }
    float holdProgress() const { return holdProg_; }
    int holdKind() const { return holdKind_; }  // 1 = arming, 2 = disarming
    const std::string& sequence() const { return buf_; }
    std::string message() const { return Clock::now() < msgUntil_ ? msg_ : std::string(); }

    void update(bool hasHand, Sym raw, float scrollRate, bool live) {
        live_ = live;
        const TP now = Clock::now();
        float dt = secs(last_, now);
        last_ = now;
        dt = std::min(dt, 0.1f);

        // a symbol is "stable" when it wins 4 of the last 5 frames
        hist_.push_back(hasHand ? raw : Sym::None);
        if (hist_.size() > 5) hist_.pop_front();
        int cnt[(int)Sym::Count] = {};
        for (Sym s : hist_) ++cnt[(int)s];
        stable_ = Sym::None;
        for (int i = 1; i < (int)Sym::Count; ++i) if (cnt[i] >= 4) stable_ = (Sym)i;

        // stale half-entered sequence (1.5 s with no new symbol)
        if (!buf_.empty() && secs(lastTok_, now) > kSeqTimeoutSec) {
            buf_.clear();
            if (armed_) say("Sequence timed out", now);
        }

        holdProg_ = 0.f;
        if (stable_ != Sym::None) {
            if (stable_ != cand_) {
                cand_ = stable_;
                candSince_ = now;
                latched_ = false;
                holdDone_ = false;
                // a fist only disarms if it starts with no sequence half-entered
                holdValid_ = armed_ && !scrollMode_ && buf_.empty();
            }

            // a stable symbol held for kTokenSec becomes one token (once per hold)
            candProg_ = latched_ ? 0.f : secs(candSince_, now) / kTokenSec;
            if (!latched_ && candProg_ >= 1.f) {
                latched_ = true;
                candProg_ = 0.f;
                onToken(stable_, now);
            }

            // hold-to-arm (open palm) and hold-to-disarm (fist)
            if (!holdDone_) {
                const float hp = secs(candSince_, now) / kHoldSec;
                if (!armed_ && stable_ == Sym::O) {
                    holdProg_ = hp;
                    holdKind_ = 1;
                    if (hp >= 1.f) {
                        armed_ = true;
                        holdDone_ = true;
                        holdProg_ = 0.f;
                        buf_.clear();
                        say("ARMED", now);
                    }
                } else if (armed_ && !scrollMode_ && stable_ == Sym::F && holdValid_) {
                    holdProg_ = hp;
                    holdKind_ = 2;
                    if (hp >= 1.f) {
                        armed_ = false;
                        holdDone_ = true;
                        holdProg_ = 0.f;
                        buf_.clear();
                        say("DISARMED", now);
                    }
                }
            }
        } else {
            cand_ = Sym::None;
            latched_ = false;
            holdDone_ = false;
            holdValid_ = false;
            candProg_ = 0.f;
        }

        // scroll mode: point = up, pinch = down (held, continuous). Leave with an open palm.
        scrollDir_ = 0;
        if (armed_ && scrollMode_) {
            if (stable_ == Sym::I) scrollDir_ = 1;
            else if (stable_ == Sym::C) scrollDir_ = -1;
            if (scrollDir_ != 0) {
                acc_ += scrollDir_ * scrollRate * dt;
                const int ticks = (int)acc_;
                if (ticks != 0) {
                    if (live_) sendWheel(ticks);
                    acc_ -= ticks;
                }
            } else {
                acc_ = 0.f;
            }
        }
    }

private:
    struct Act {
        std::string name;
        std::function<void()> fn;
    };

    static float secs(TP a, TP b) { return std::chrono::duration<float>(b - a).count(); }

    void say(const std::string& m, TP now) {
        msg_ = m;
        msgUntil_ = now + std::chrono::milliseconds(2200);
    }

    void onToken(Sym s, TP now) {
        if (!armed_) return;  // while disarmed only the open-palm hold does anything

        // inside scroll mode the only token that matters is open palm = exit
        if (scrollMode_) {
            if (s == Sym::O) {
                scrollMode_ = false;
                buf_.clear();
                say("Scroll mode off", now);
            }
            return;
        }

        if (secs(lastTok_, now) > kSeqTimeoutSec) buf_.clear();
        // no command starts with a fist, so a lone fist is the disarm hold, not a symbol
        if (buf_.empty() && s == Sym::F) return;
        lastTok_ = now;
        buf_.push_back(kLetter[(int)s]);

        auto it = table_.find(buf_);
        if (it != table_.end()) {
            say(std::string(live_ ? "" : "[dry run] ") + it->second.name, now);
            it->second.fn();
            buf_.clear();
            return;
        }
        // not a command: is it at least the start of one?
        bool prefix = false;
        for (const auto& kv : table_)
            if (kv.first.rfind(buf_, 0) == 0) prefix = true;
        if (!prefix) {
            say("Invalid sequence, cancelled", now);
            buf_.clear();
        }
    }

    static constexpr float kTokenSec = 0.3f;       // hold a symbol this long to enter it
    static constexpr float kSeqTimeoutSec = 1.5f;  // gap that cancels a half-entered sequence
    static constexpr float kHoldSec = 1.0f;        // hold open palm / fist this long to arm / disarm

    std::map<std::string, Act> table_;
    std::deque<Sym> hist_;
    Sym stable_ = Sym::None, cand_ = Sym::None;
    bool latched_ = false, holdDone_ = false, holdValid_ = false;
    bool armed_ = false, scrollMode_ = false, live_ = false;
    int scrollDir_ = 0, holdKind_ = 0;
    float candProg_ = 0.f, holdProg_ = 0.f, acc_ = 0.f;
    std::string buf_, msg_;
    TP candSince_{}, lastTok_{}, msgUntil_{}, last_{};
};

// keep running at full speed when the window is minimized or in the background
static void disablePowerThrottling() {
    PROCESS_POWER_THROTTLING_STATE s{};
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
#ifdef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
    s.ControlMask |= PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
#endif
    s.StateMask = 0;  // 0 = throttling off
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof(s));
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
}

// ---------------------------------------------------------------- main
int main() {
    disablePowerThrottling();
    const std::string dir = MODEL_DIR;
    try {
        PalmDetector palmDet(dir + "/palm_detection_mediapipe_2023feb.onnx");
        HandPose handPose(dir + "/handpose_estimation_mediapipe_2023feb.onnx");

        cv::VideoCapture cap(0);
        if (!cap.isOpened()) { std::cerr << "no camera\n"; return 1; }

        static const int CONN[][2] = {
            {0,1},{1,2},{2,3},{3,4},{0,5},{5,6},{6,7},{7,8},{5,9},{9,10},{10,11},{11,12},
            {9,13},{13,14},{14,15},{15,16},{13,17},{17,18},{18,19},{19,20},{0,17}};

        SequenceEngine engine;

        int speedSlider = 50;  // 1..100 maps to 0.2..20 wheel ticks per second
        int liveKeys = 1;      // 0 = dry run (nothing is sent), 1 = live
        // cv::namedWindow("controls", cv::WINDOW_NORMAL);
        // cv::resizeWindow("controls", 460, 110);
        // cv::createTrackbar("Scroll speed", "controls", &speedSlider, 100);
        // cv::createTrackbar("Keys 0=dry 1=live", "controls", &liveKeys, 1);

        int frameCount = 0;
        cv::Mat frame;
        cv::TickMeter tm;
        while (cap.read(frame)) {
            cv::flip(frame, frame, 1);
            tm.reset(); tm.start();
            const std::vector<Palm> palms = palmDet.detect(frame, 1);
            bool hasHand = false;
            Sym raw = Sym::None;
            float pinchR = 0.f, reach = 0.f;

            for (const auto& palm : palms) {
                std::vector<cv::Point2f> lm;
                if (!handPose.infer(frame, palm, lm)) continue;
                hasHand = true;
                for (auto& c : CONN)
                    cv::line(frame, lm[c[0]], lm[c[1]], {0, 255, 0}, 2);
                for (auto& p : lm) cv::circle(frame, p, 4, {0, 0, 255}, -1);
                const auto f = fingersUp(lm);
                const std::string s = "T" + std::to_string(f[0]) + " I" + std::to_string(f[1]) +
                    " M" + std::to_string(f[2]) + " R" + std::to_string(f[3]) + " P" + std::to_string(f[4]);
                const cv::Point org((int)lm[0].x - 40, std::max(20, (int)lm[0].y + 30));
                cv::putText(frame, s, org, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 255}, 2);
                raw = classify(f, lm, pinchR, reach);
                break;
            }

            const float rate = std::max(1, speedSlider) / 5.0f;
            engine.update(hasHand, raw, rate, liveKeys == 1);
            tm.stop();

            // ---- HUD
            const int H = frame.rows, W = frame.cols;
            cv::putText(frame, cv::format("%.1f ms", tm.getTimeMilli()), {10, 25},
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 0}, 2);
            cv::putText(frame, liveKeys ? "LIVE KEYS" : "DRY RUN", {W - 150, 25},
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, liveKeys ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255), 2);
            if (hasHand) {
                cv::putText(frame, cv::format("pinch %.2f  reach %.2f", pinchR, reach), {10, 48},
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, {200, 200, 200}, 1);
                if (engine.stable() != Sym::None)
                    cv::putText(frame, kSymName[(int)engine.stable()], {10, 78},
                                cv::FONT_HERSHEY_SIMPLEX, 0.9, {255, 0, 255}, 2);
            }
            if (engine.tokenProgress() > 0.f) {
                cv::rectangle(frame, {10, 88}, {130, 98}, {255, 255, 255}, 1);
                cv::rectangle(frame, {10, 88},
                              {10 + (int)(120 * std::min(1.f, engine.tokenProgress())), 98},
                              {255, 255, 255}, -1);
            }
            if (engine.holdProgress() > 0.f) {
                const bool arming = engine.holdKind() == 1;
                const cv::Scalar col = arming ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
                cv::putText(frame, arming ? "ARMING..." : "DISARMING...", {10, 120},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, col, 2);
                cv::rectangle(frame, {10, 126}, {130, 138}, col, 1);
                cv::rectangle(frame, {10, 126},
                              {10 + (int)(120 * std::min(1.f, engine.holdProgress())), 138}, col, -1);
            }

            if (engine.scrollMode()) {
                cv::putText(frame, "SCROLL MODE: point=up  pinch=down  open palm=exit", {10, H - 20},
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 200, 255}, 2);
                if (engine.scrollDir() != 0)
                    cv::putText(frame, engine.scrollDir() > 0 ? "SCROLL UP" : "SCROLL DOWN", {10, H - 80},
                                cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 200, 255}, 2);
            } else if (engine.armed()) {
                cv::putText(frame, "ARMED  (hold fist 1s to disarm)", {10, H - 20},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2);
            } else {
                cv::putText(frame, "DISARMED  (hold open palm 1s to arm)", {10, H - 20},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 255}, 2);
            }
            if (!engine.sequence().empty()) {
                std::string spaced;
                for (char ch : engine.sequence()) { spaced += ch; spaced += ' '; }
                cv::putText(frame, "SEQ: " + spaced, {10, H - 50}, cv::FONT_HERSHEY_SIMPLEX, 0.8,
                            {255, 255, 255}, 2);
            }
            const std::string msg = engine.message();
            if (!msg.empty())
                cv::putText(frame, msg, {10, H - 110}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 255}, 2);

            cv::imshow("hands", frame);
            const int key = cv::waitKey(1) & 0xFF;
            if (key == 27 || key == 'q') break;
            ++frameCount;
            // window was closed with the X button (a minimized window still exists)
            if (frameCount > 10 && FindWindowA(nullptr, "hands") == nullptr) break;
            // global quit hotkey, works from any window: Ctrl + Alt + Q
            if ((GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_MENU) & 0x8000) &&
                (GetAsyncKeyState('Q') & 0x8000)) break;
        }
    } catch (const cv::Exception& e) {
        std::cerr << "OpenCV error: " << e.what() << "\n"
                  << "Check that both .onnx files are in: " << dir << "\n";
        return 1;
    }
}