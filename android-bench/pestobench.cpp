// On-device PESTO inference benchmark (Android arm64).
// Mirrors bench_cpu.py: single-thread, back-to-back (core clocked) + paced
// (idle one frame between inferences, as a real tuner does -> governor downclocks).
// Reports per-inference median ms and the real-time factor (inf / frame_period).
//
// usage: pestobench <model.onnx> <sample_rate> <chunk> [threads=1] [ep=cpu|nnapi]
#include "onnxruntime_cxx_api.h"
#include "nnapi_provider_factory.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.onnx> <sample_rate> <chunk>\n", argv[0]);
        return 1;
    }
    const char* model = argv[1];
    const int sr = std::atoi(argv[2]);
    const int chunk = std::atoi(argv[3]);
    const int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    const std::string ep = argc > 5 ? argv[5] : "cpu";
    const double frame_ms = 1000.0 * chunk / sr;
    const char* tag = model;  // for the printout

    try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pestobench");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(threads);
    so.SetInterOpNumThreads(1);
    so.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    if (ep == "nnapi")
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(so, 0));
    Ort::Session sess(env, model, so);

    const int64_t cacheSize =
        sess.GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape()[1];
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<float> cache(cacheSize, 0.f), audio(chunk);
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 0.1f);
    for (auto& v : audio) v = nd(rng);

    std::array<int64_t, 2> ashape{1, chunk};
    std::array<int64_t, 2> cshape{1, cacheSize};
    const char* innames[] = {"audio", "cache"};
    const char* outnames[] = {"prediction", "confidence", "volume", "activations", "cache_out"};

    auto run = [&]() {
        std::array<Ort::Value, 2> ins{
            Ort::Value::CreateTensor<float>(mem, audio.data(), audio.size(), ashape.data(), 2),
            Ort::Value::CreateTensor<float>(mem, cache.data(), cache.size(), cshape.data(), 2)};
        auto outs = sess.Run(Ort::RunOptions{nullptr}, innames, ins.data(), 2, outnames, 5);
        const float* co = outs[4].GetTensorData<float>();
        std::copy(co, co + cacheSize, cache.begin());
    };

    for (int i = 0; i < 20; ++i) run();  // warm up

    std::vector<double> bt;
    for (int i = 0; i < 200; ++i) {
        auto t = clk::now();
        run();
        bt.push_back(ms_since(t));
    }

    std::vector<double> pc;
    const int npaced = static_cast<int>(3000.0 / frame_ms);
    for (int i = 0; i < npaced; ++i) {
        auto t = clk::now();
        run();
        const double e = ms_since(t);
        pc.push_back(e);
        const double rem = frame_ms - e;
        if (rem > 0)
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(rem));
    }

    const double btm = median(bt), pcm = median(pc);
    std::printf("%-26s t=%d %-5s frame=%5.1fms | b2b %6.2fms (RT %.2f) | PACED %6.2fms (RT %.2f)\n",
                tag, threads, ep.c_str(), frame_ms, btm, btm / frame_ms, pcm, pcm / frame_ms);
    } catch (const std::exception& e) {
        std::printf("%-26s t=%d %-5s  FAILED: %s\n", tag, threads, ep.c_str(), e.what());
    }
    return 0;
}
