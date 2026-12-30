#pragma warning(push, 0) // hide warnings from the generated header
#include "app.h"        // generated from app.slint
#pragma warning(pop)
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <thread>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#pragma warning(disable : 4099) // class/struct mismatch between Slint and Windows headers
#include <windows.h>
#include <shobjidl.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static std::string u8(const fs::path& p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

// ---------- Unicode-safe image I/O ----------
static cv::Mat readImage(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(f)), {});
    return data.empty() ? cv::Mat() : cv::imdecode(data, cv::IMREAD_COLOR);
}

static bool writeImage(fs::path p, const cv::Mat& img) {
    if (!p.has_extension()) p += ".png";
    std::vector<uchar> data;
    if (img.empty() || !cv::imencode(u8(p.extension()), img, data)) return false;
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    return f.good();
}

// ---------- Native Windows dialogs (empty path = cancelled) ----------
enum class Pick { Model, Image, Video, Folder, Save };

static fs::path pickPath(Pick kind) {
    IFileDialog* dlg = nullptr;
    const CLSID& id = kind == Pick::Save ? CLSID_FileSaveDialog : CLSID_FileOpenDialog;
    if (FAILED(CoCreateInstance(id, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg)))) return {};

    COMDLG_FILTERSPEC filter{ L"Images", L"*.jpg;*.jpeg;*.png;*.bmp;*.webp" };
    if (kind == Pick::Model) filter = { L"ONNX model", L"*.onnx" };
    if (kind == Pick::Video) filter = { L"Videos", L"*.mp4;*.avi;*.mov;*.mkv;*.wmv;*.webm" };
    if (kind == Pick::Save)  filter = { L"PNG / JPEG", L"*.png;*.jpg" };

    if (kind == Pick::Folder) {
        DWORD options = 0;
        dlg->GetOptions(&options);
        dlg->SetOptions(options | FOS_PICKFOLDERS);
    } else {
        dlg->SetFileTypes(1, &filter);
    }
    if (kind == Pick::Save) {
        dlg->SetFileName(L"result.png");
        dlg->SetDefaultExtension(L"png");
    }

    fs::path result;
    IShellItem* item = nullptr;
    if (SUCCEEDED(dlg->Show(GetActiveWindow())) && SUCCEEDED(dlg->GetResult(&item))) {
        PWSTR path = nullptr;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
            result = path;
            CoTaskMemFree(path);
        }
        item->Release();
    }
    dlg->Release();
    return result;
}

// ---------- Detector ----------
struct Det {
    cv::Rect2f box;
    float score;
    int cls;
};

static const std::vector<std::string> CLASSES = {
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
    "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
    "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
    "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
    "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote",
    "keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book",
    "clock","vase","scissors","teddy bear","hair drier","toothbrush"
};

// Golden-angle hue spacing gives each class its own color
static cv::Scalar classColor(int cls) {
    int hue = static_cast<int>(cls * 137.508) % 180;
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 230 - (cls % 3) * 45, 255 - (cls % 4) * 30)), bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(c[0], c[1], c[2]);
}

class Detector {
    Ort::Env env{ ORT_LOGGING_LEVEL_WARNING, "YOLOv9" };
    std::unique_ptr<Ort::Session> session;
    std::string inName, outName;
    int inW = 640, inH = 480;

    // Raw output rows: x1, y1, x2, y2, score, class (model coordinates)
    static std::vector<float> run(Ort::Session& s, const std::string& in, const std::string& out,
                                  cv::Mat& blob, int w, int h) {
        std::array<int64_t, 4> dims{ 1, 3, h, w };
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(mem, blob.ptr<float>(), blob.total(), dims.data(), dims.size());
        const char* inPtr = in.c_str();
        const char* outPtr = out.c_str();
        auto res = s.Run(Ort::RunOptions{ nullptr }, &inPtr, &tensor, 1, &outPtr, 1);
        size_t n = res.front().GetTensorTypeAndShapeInfo().GetElementCount();
        if (n % 6 != 0) throw std::runtime_error("Unexpected output shape: expected N x 6");
        const float* p = res.front().GetTensorData<float>();
        return std::vector<float>(p, p + n);
    }

public:
    std::string device, name;
    bool ready() const { return session != nullptr; }

    // Tries CUDA first, then CPU. The old model is kept if loading fails.
    void load(const fs::path& path) {
        std::string error;
        for (bool gpu : { true, false }) {
            try {
                Ort::SessionOptions opt;
                opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                if (gpu) {
                    OrtCUDAProviderOptionsV2* cuda = nullptr;
                    Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda));
                    std::unique_ptr<OrtCUDAProviderOptionsV2, void(*)(OrtCUDAProviderOptionsV2*)> guard(
                        cuda, [](OrtCUDAProviderOptionsV2* c) { Ort::GetApi().ReleaseCUDAProviderOptions(c); });
                    opt.AppendExecutionProvider_CUDA_V2(*cuda);
                }
                auto s = std::make_unique<Ort::Session>(env, path.c_str(), opt);
                Ort::AllocatorWithDefaultOptions alloc;
                std::string in = s->GetInputNameAllocated(0, alloc).get();
                std::string out = s->GetOutputNameAllocated(0, alloc).get();
                auto shape = s->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
                int h = shape.size() == 4 && shape[2] > 0 ? static_cast<int>(shape[2]) : 480;
                int w = shape.size() == 4 && shape[3] > 0 ? static_cast<int>(shape[3]) : 640;

                int sizes[4] = { 1, 3, h, w };
                cv::Mat warmup(4, sizes, CV_32F, cv::Scalar(0));
                run(*s, in, out, warmup, w, h); // surfaces GPU problems now

                session = std::move(s);
                inName = in; outName = out; inW = w; inH = h;
                device = gpu ? "GPU (CUDA)" : "CPU";
                name = u8(path.filename());
                return;
            } catch (const std::exception& e) {
                error = e.what();
            }
        }
        throw std::runtime_error(error);
    }

    std::vector<Det> detect(const cv::Mat& bgr, float conf, float iou) {
        cv::Mat blob = cv::dnn::blobFromImage(bgr, 1.0 / 255.0, cv::Size(inW, inH), cv::Scalar(), true, false);
        std::vector<float> out = run(*session, inName, outName, blob, inW, inH);

        float sx = static_cast<float>(bgr.cols) / inW, sy = static_cast<float>(bgr.rows) / inH;
        std::vector<Det> all;
        for (size_t i = 0; i + 5 < out.size(); i += 6) {
            if (out[i + 4] < conf) continue;
            cv::Rect2f box(out[i] * sx, out[i + 1] * sy, (out[i + 2] - out[i]) * sx, (out[i + 3] - out[i + 1]) * sy);
            all.push_back({ box, out[i + 4], static_cast<int>(std::lround(out[i + 5])) });
        }

        // Class-aware NMS
        std::sort(all.begin(), all.end(), [](const Det& a, const Det& b) { return a.score > b.score; });
        std::vector<Det> keep;
        for (const Det& d : all) {
            bool overlaps = std::any_of(keep.begin(), keep.end(), [&](const Det& k) {
                float inter = (d.box & k.box).area();
                return d.cls == k.cls && inter / (d.box.area() + k.box.area() - inter + 1e-6f) > iou;
            });
            if (!overlaps) keep.push_back(d);
        }
        return keep;
    }
};

static void drawLabel(cv::Mat& img, const std::string& text, cv::Point at, cv::Scalar bg, double scale) {
    int thick = std::max(1, static_cast<int>(scale * 2)), base = 0;
    cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thick, &base);
    at.x = std::clamp(at.x, 0, std::max(0, img.cols - sz.width - 6));
    at.y = std::clamp(at.y, sz.height + 8, std::max(sz.height + 8, img.rows - base));
    cv::rectangle(img, { at.x, at.y - sz.height - 8 }, { at.x + sz.width + 6, at.y + base }, bg, cv::FILLED);
    bool light = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2] > 140;
    cv::putText(img, text, { at.x + 3, at.y - 3 }, cv::FONT_HERSHEY_SIMPLEX, scale,
                light ? cv::Scalar::all(0) : cv::Scalar::all(255), thick, cv::LINE_AA);
}

static void drawDetections(cv::Mat& img, const std::vector<Det>& dets) {
    double scale = std::clamp(std::max(img.cols, img.rows) / 1400.0, 0.5, 1.6);
    int thick = std::max(2, static_cast<int>(scale * 3));
    for (const Det& d : dets) {
        if (d.cls < 0) continue;
        std::string label = d.cls < static_cast<int>(CLASSES.size()) ? CLASSES[d.cls] : "class " + std::to_string(d.cls);
        cv::Scalar color = classColor(d.cls);
        cv::rectangle(img, cv::Rect(d.box), color, thick, cv::LINE_AA);
        drawLabel(img, label + cv::format(" %.2f", d.score), cv::Point(d.box.tl()), color, scale);
    }
}

// ---------- Controller: one worker thread owns the model and capture ----------
enum Mode { IMAGE, VIDEO, WEBCAM, FOLDER };

class Controller {
    slint::ComponentWeakHandle<App> ui;
    Detector det;
    cv::VideoCapture cap;
    cv::Mat still, lastFrame, shown;
    std::vector<fs::path> folderFiles, picked;
    std::vector<int> cameras;
    size_t camPos = 0;
    int mode = IMAGE;
    bool playing = false;
    double frameDelay = 0, fps = 0;
    std::mt19937 rng{ std::random_device{}() };
    std::atomic<bool> framePending{ false };

    std::deque<std::function<void()>> jobs;
    std::mutex mutex;
    std::condition_variable wake;
    bool quit = false;
    std::thread worker;

    template <class F> void onUi(F f) {
        slint::invoke_from_event_loop([w = ui, f] {
            if (auto h = w.lock()) f(**h);
        });
    }
    void status(const std::string& s) {
        onUi([s](const App& a) { a.set_status(slint::SharedString(s)); });
    }
    void setPlaying(bool on) {
        playing = on;
        onUi([on](const App& a) { a.set_playing(on); });
    }
    // One row per class: color, name, count, best confidence
    static std::vector<ResultRow> summarize(const std::vector<Det>& dets) {
        std::map<int, std::pair<int, float>> byClass;
        for (const Det& d : dets) {
            if (d.cls < 0) continue;
            auto& entry = byClass[d.cls];
            ++entry.first;
            entry.second = std::max(entry.second, d.score);
        }
        std::vector<ResultRow> rows;
        for (const auto& [cls, v] : byClass) {
            cv::Scalar col = classColor(cls);
            ResultRow row;
            row.tint = slint::Color::from_rgb_uint8(static_cast<uint8_t>(col[2]), static_cast<uint8_t>(col[1]), static_cast<uint8_t>(col[0]));
            row.name = slint::SharedString(cls < static_cast<int>(CLASSES.size()) ? CLASSES[cls] : "class " + std::to_string(cls));
            row.count = v.first;
            row.best = slint::SharedString(cv::format("%.2f", v.second));
            rows.push_back(row);
        }
        std::stable_sort(rows.begin(), rows.end(), [](const ResultRow& a, const ResultRow& b) { return a.count > b.count; });
        return rows;
    }
    void show(const cv::Mat& bgr, const std::vector<Det>& dets) {
        shown = bgr;
        if (playing && framePending.exchange(true)) return; // UI busy: skip this frame
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        auto rows = summarize(dets);
        int total = static_cast<int>(dets.size());
        onUi([this, rgb, rows, total](const App& a) {
            a.set_results(std::make_shared<slint::VectorModel<ResultRow>>(rows));
            a.set_total(total);
            slint::SharedPixelBuffer<slint::Rgb8Pixel> buf(rgb.cols, rgb.rows);
            std::memcpy(buf.begin(), rgb.data, rgb.total() * 3);
            a.set_frame(slint::Image(buf));
            a.set_has_frame(true);
            framePending = false;
        });
    }
    void needModel() const {
        if (!det.ready()) throw std::runtime_error("Load an ONNX model first");
    }

    // Detect on one frame; returns the number of objects
    size_t annotate(const cv::Mat& src, float conf, float iou, bool withFps) {
        needModel();
        auto start = Clock::now();
        cv::Mat vis = src.clone();
        auto dets = det.detect(src, conf, iou);
        drawDetections(vis, dets);
        if (withFps) {
            double now = 1.0 / std::max(1e-6, std::chrono::duration<double>(Clock::now() - start).count());
            now = frameDelay > 0 ? std::min(now, 1.0 / frameDelay) : now;
            fps = fps == 0 ? now : 0.9 * fps + 0.1 * now;
            drawLabel(vis, cv::format("FPS %.1f", fps), { 10, 40 }, cv::Scalar(61, 83, 229),
                      std::clamp(vis.cols / 1000.0, 0.6, 1.4));
        }
        show(vis, dets);
        return dets.size();
    }

    // 2 x 2 grid of 960x540 cells; boxes are drawn after resizing so text stays sharp
    void renderGrid() {
        needModel();
        const int cw = 960, ch = 540;
        cv::Mat grid(ch * 2, cw * 2, CV_8UC3, cv::Scalar(32, 8, 16));
        std::vector<Det> found;
        for (size_t i = 0; i < picked.size() && i < 4; ++i) {
            cv::Mat img = readImage(picked[i]);
            if (img.empty()) continue;
            auto dets = det.detect(img, confValue, iouValue);
            double s = std::min((cw - 8.0) / img.cols, (ch - 8.0) / img.rows);
            cv::Mat thumb;
            cv::resize(img, thumb, {}, s, s, s < 1 ? cv::INTER_AREA : cv::INTER_CUBIC);
            for (Det& d : dets) {
                float f = static_cast<float>(s);
                d.box = { d.box.x * f, d.box.y * f, d.box.width * f, d.box.height * f };
            }
            drawDetections(thumb, dets);
            int x = static_cast<int>(i % 2) * cw + (cw - thumb.cols) / 2;
            int y = static_cast<int>(i / 2) * ch + (ch - thumb.rows) / 2;
            thumb.copyTo(grid(cv::Rect(x, y, thumb.cols, thumb.rows)));
            found.insert(found.end(), dets.begin(), dets.end());
        }
        show(grid, found);
        status(cv::format("%zu random images, %zu objects", picked.size(), found.size()));
    }

    void shuffle() {
        if (folderFiles.empty()) throw std::runtime_error("Select a folder that contains images first");
        std::shuffle(folderFiles.begin(), folderFiles.end(), rng);
        picked.assign(folderFiles.begin(), folderFiles.begin() + std::min<size_t>(4, folderFiles.size()));
        renderGrid();
    }

    void release() {
        setPlaying(false);
        cap.release();
        lastFrame.release();
        fps = 0;
        frameDelay = 0;
    }
    void clear() {
        release();
        still.release();
        shown.release();
        picked.clear();
        onUi([](const App& a) {
            a.set_frame(slint::Image());
            a.set_has_frame(false);
            a.set_results(std::make_shared<slint::VectorModel<ResultRow>>());
            a.set_total(0);
        });
    }

    void scanCameras() {
        release();
        cameras.clear();
        status("Scanning cameras...");
        for (int i = 0; i < 6; ++i) {
            cv::VideoCapture test(i, cv::CAP_DSHOW);
            if (test.isOpened()) cameras.push_back(i);
        }
        camPos = 0;
        status(cv::format("Found %zu camera(s)", cameras.size()));
    }
    void startCamera() {
        needModel();
        if (cameras.empty()) scanCameras();
        if (cameras.empty()) throw std::runtime_error("No webcam found. Connect one and press Rescan cameras");
        release();
        if (!cap.open(cameras[camPos], cv::CAP_DSHOW)) throw std::runtime_error("Cannot open webcam (is it in use?)");
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        setPlaying(true);
        status(cv::format("Webcam %zu of %zu running (%s)", camPos + 1, cameras.size(), det.device.c_str()));
    }

    void rewind() {
        setPlaying(false);
        fps = 0;
        cap.set(cv::CAP_PROP_POS_FRAMES, 0);
        if (cap.read(lastFrame)) annotate(lastFrame, confValue, iouValue, false);
        cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    }

    void step() {
        auto start = Clock::now();
        cv::Mat frame;
        if (!cap.read(frame)) {
            setPlaying(false);
            if (mode == VIDEO) cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            status(mode == VIDEO ? "Video finished. Press Play to replay" : "Webcam stopped sending frames");
            return;
        }
        lastFrame = frame.clone();
        annotate(lastFrame, confValue, iouValue, true);
        if (frameDelay > 0) // play video no faster than its own frame rate
            std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(frameDelay)));
    }

    void loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return quit || playing || !jobs.empty(); });
                if (quit) return;
                if (!jobs.empty()) { job = std::move(jobs.front()); jobs.pop_front(); }
            }
            try {
                if (job) job();
                else step();
            } catch (const std::exception& e) {
                setPlaying(false);
                status(std::string("Error: ") + e.what());
            }
        }
    }

public:
    std::atomic<float> confValue{ 0.30f }, iouValue{ 0.40f };
    std::atomic<bool> refreshQueued{ false };

    explicit Controller(slint::ComponentHandle<App> app) : ui(app) {
        worker = std::thread([this] { loop(); });
    }
    ~Controller() {
        { std::lock_guard lock(mutex); quit = true; }
        wake.notify_one();
        worker.join();
    }
    void post(std::function<void()> job) {
        { std::lock_guard lock(mutex); jobs.push_back(std::move(job)); }
        wake.notify_one();
    }

    // All methods below are queued with post()
    void loadModel(const fs::path& p) {
        status("Loading model...");
        det.load(p);
        std::string info = det.name + "  |  " + det.device;
        onUi([info](const App& a) { a.set_model_info(slint::SharedString(info)); });
        status("Model ready on " + det.device);
        refresh();
    }
    void setMode(int m) {
        mode = m;
        clear();
        status(det.ready() ? "Ready" : "Load an ONNX model to begin");
    }
    void openImage(const fs::path& p) {
        still = readImage(p);
        if (still.empty()) throw std::runtime_error("Cannot read that image");
        size_t n = annotate(still, confValue, iouValue, false);
        status(u8(p.filename()) + ": " + std::to_string(n) + " objects");
    }
    void openVideo(const fs::path& p) {
        needModel();
        release();
        if (!cap.open(u8(p))) throw std::runtime_error("Cannot open that video");
        double source = cap.get(cv::CAP_PROP_FPS);
        frameDelay = source > 1 && source < 240 ? 1.0 / source : 1.0 / 30;
        setPlaying(true);
        status("Playing " + u8(p.filename()));
    }
    void openFolder(const fs::path& dir) {
        folderFiles.clear();
        for (const auto& e : fs::directory_iterator(dir)) {
            std::string ext = u8(e.path().extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (e.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp"))
                folderFiles.push_back(e.path());
        }
        shuffle();
    }
    // Redraw non-running content after a threshold or model change
    void refresh() {
        refreshQueued = false;
        if (!det.ready() || playing) return;
        if (mode == IMAGE && !still.empty()) annotate(still, confValue, iouValue, false);
        else if (mode == FOLDER && !picked.empty()) renderGrid();
        else if (mode == VIDEO && !lastFrame.empty()) annotate(lastFrame, confValue, iouValue, false);
    }
    void save(const fs::path& p) {
        status(writeImage(p, shown) ? "Saved " + u8(p) : "Could not save the image");
    }
    void command(const std::string& c) {
        if (c == "clear") { clear(); status("Cleared"); }
        else if (c == "shuffle") shuffle();
        else if (c == "toggle" && cap.isOpened()) { setPlaying(!playing); status(playing ? "Playing" : "Paused"); }
        else if (c == "stop" && cap.isOpened()) { rewind(); status("Stopped"); }
        else if (c == "cam-start") startCamera();
        else if (c == "cam-stop") { release(); status("Webcam stopped"); }
        else if (c == "rescan") scanCameras();
        else if (c == "cam-swap") {
            if (cameras.size() < 2) { status("Only one camera known. Connect another and press Rescan cameras"); return; }
            camPos = (camPos + 1) % cameras.size();
            startCamera();
        }
        else if (c == "capture" && !shown.empty()) {
            fs::create_directories("captures");
            fs::path file = fs::path("captures") / ("capture_" + std::to_string(std::time(nullptr)) + "_"
                + std::to_string(Clock::now().time_since_epoch().count() % 100000) + ".png");
            save(fs::absolute(file));
        }
    }
};

int main() {
#ifdef NDEBUG
    FreeConsole(); // Release: close the console window. Debug keeps it.
#endif
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    auto ui = App::create();
    Controller ctl(ui);

    ui->on_action([&](const slint::SharedString& action) {
        std::string a(action.data());
        auto withPath = [&](Pick kind, void (Controller::*method)(const fs::path&)) {
            fs::path p = pickPath(kind);
            if (!p.empty()) ctl.post([&ctl, method, p] { (ctl.*method)(p); });
        };
        if (a == "model") withPath(Pick::Model, &Controller::loadModel);
        else if (a == "open-image") withPath(Pick::Image, &Controller::openImage);
        else if (a == "open-video") withPath(Pick::Video, &Controller::openVideo);
        else if (a == "open-folder") withPath(Pick::Folder, &Controller::openFolder);
        else if (a == "save") withPath(Pick::Save, &Controller::save);
        else ctl.post([&ctl, a] { ctl.command(a); });
    });
    ui->on_mode_picked([&](int m) { ctl.post([&ctl, m] { ctl.setMode(m); }); });
    ui->on_thresholds_changed([&] {
        ctl.confValue = ui->get_conf();
        ctl.iouValue = ui->get_iou();
        if (!ctl.refreshQueued.exchange(true)) ctl.post([&ctl] { ctl.refresh(); });
    });

    // Default model: working directory, then next to the exe
    wchar_t exe[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    fs::path model = L"v9-s_mit.onnx";
    if (!fs::exists(model)) model = fs::path(exe).parent_path() / model;
    if (fs::exists(model)) ctl.post([&ctl, model] { ctl.loadModel(model); });
    else ctl.post([&ctl] { ctl.setMode(IMAGE); });

    ui->show();
    slint::Timer::single_shot(std::chrono::milliseconds(200), [&] {
        ui->window().set_maximized(true);
        EnumThreadWindows(GetCurrentThreadId(), [](HWND w, LPARAM) -> BOOL {
            if (IsWindowVisible(w) && !GetWindow(w, GW_OWNER)) ShowWindow(w, SW_MAXIMIZE);
            return TRUE;
        }, 0);
    });
    slint::run_event_loop();
    ui->hide();
    return 0;
}
