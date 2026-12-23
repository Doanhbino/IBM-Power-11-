// camcore: C++ capacity core for the RT-DETR traffic pipeline on Power11 + Spyre (phase 1: CPU side real, Spyre side modelled).
//
// What is REAL here (the CPU work that limits cameras per server):
//   * RTSP ingest + decode (libavformat / libavcodec, one decoder thread per camera, every frame decoded, like a real system)
//   * letterbox 640x640 + uint8 -> FP16 NCHW (lookup table; this is the card-input tensor the Python worker builds today)
//   * RT-DETR decoder (decoder_cut_q300_r.onnx) through the ONNX Runtime C API, one session per worker thread, 1 intra-op thread
//   * post-processing (sigmoid / max over classes / threshold)
// What is MODELLED (no C++ API for Spyre exists yet; the card is reachable only through torch_sendnn in Python):
//   * the Spyre card: a worker per card that takes --device-ms of wall time per frame (the whole encoder call, Python-measured 36-43 ms) and,
//     if given, spends --aifi-ms of that time burning CPU (the CPU AIFI block + Python/torch glue that today runs inside the card worker). With --aifi-ms 0 the CPU
//     cost of that block is NOT included, so cameras/server is optimistic by that amount. Calibrate it from the Python bench.
//   * decoder inputs are fixed random encoder-shaped tensors (op cost does not depend on values; detections are meaningless).
//
// Build on the server: see Makefile (needs the conda ffenv headers). Without libav (dev machine) it builds with a synthetic frame source.
//   ./camcore --rtsp-file cams.txt --sweep 8 12 16 --fps 5 --seconds 60 --cards 8 --device-ms 40 --dec-threads 15
//             --ort /path/to/libonnxruntime.so.1.27.0 --model decoder_cut_q300_r.onnx
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

#include "third_party/onnxruntime/onnxruntime_c_api.h"

#ifdef CAMCORE_LIBAV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}
#endif

using Clock = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
static constexpr int SIZE = 640;
static constexpr size_t PLANE = (size_t)SIZE * SIZE;

// ------------------------------------------------------------------------------------------------------- options
struct Opt {
    std::string rtsp_file, model = "decoder_cut_q300_r.onnx", ort = "libonnxruntime.so";
    std::vector<int> sweep{4};
    double fps = 5.0, seconds = 60.0, warmup = 8.0, device_ms = 40.0, aifi_ms = 0.0, sla_ms = 1000.0, max_drop = 0.05, src_fps = 25.0, thr = 0.25;
    int cards = 8, dec_threads = 15, slots = 4;
};

// ------------------------------------------------------------------------------------------------------- helpers
static uint16_t float_to_half(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
    if (e == 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
    int ne = (int)e - 127 + 15;
    if (ne >= 31) return sign | 0x7c00;
    if (ne <= 0) {
        if (ne < -10) return sign;
        m |= 0x800000; int sh = 14 - ne; uint32_t h = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return sign | h;
    }
    uint32_t h = ((uint32_t)ne << 10) | (m >> 13), rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return sign | h;
}
static uint16_t LUT[256];
static void init_lut() { for (int i = 0; i < 256; i++) LUT[i] = float_to_half(i / 255.0f); }

static double pct(std::vector<double>& v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)std::llround(p / 100.0 * (v.size() - 1)))];
}

// password may contain '@', '$', '#' ...: percent-encode it (same rule as bench_server.normalise_rtsp: the last '@' before the path splits)
static std::string normalise_rtsp(const std::string& url) {
    if (url.rfind("rtsp://", 0) != 0) { std::fprintf(stderr, "not an rtsp:// URL (line hidden)\n"); std::exit(2); }
    std::string rest = url.substr(7);
    size_t last_at = rest.rfind('@');
    size_t slash = rest.find('/', last_at == std::string::npos ? 0 : last_at + 1);
    size_t at = rest.rfind('@', slash == std::string::npos ? std::string::npos : slash);
    if (at == std::string::npos) return url;
    std::string cred = rest.substr(0, at), user = cred, pw;
    size_t c = cred.find(':');
    if (c != std::string::npos) { user = cred.substr(0, c); pw = cred.substr(c + 1); }
    auto enc = [](const std::string& s) {
        std::string o; char b[4];
        for (unsigned char ch : s) {
            if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~') o += (char)ch;
            else { std::snprintf(b, sizeof b, "%%%02X", ch); o += b; }
        }
        return o;
    };
    return "rtsp://" + enc(user) + ":" + enc(pw) + "@" + rest.substr(at + 1);
}
static std::vector<std::string> load_urls(const std::string& path) {
    std::ifstream f(path); std::vector<std::string> u; std::string l;
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    while (std::getline(f, l)) {
        size_t a = l.find_first_not_of(" \t\r\n"), b = l.find_last_not_of(" \t\r\n");
        if (a == std::string::npos || l[a] == '#') continue;
        u.push_back(normalise_rtsp(l.substr(a, b - a + 1)));
    }
    return u;
}

// ------------------------------------------------------------------------------------------------------- frames, queues
struct Frame {
    int cam = 0, card = 0;
    double t_cap = 0, prep_ms = 0;
    std::vector<uint16_t> x;   // FP16 NCHW [1,3,640,640]
    Frame() : x(3 * PLANE, LUT[114]) {}
};
template <class T> struct Queue {
    std::mutex m; std::condition_variable cv; std::deque<T> q; bool closed = false;
    void push(T v) { { std::lock_guard<std::mutex> l(m); q.push_back(std::move(v)); } cv.notify_one(); }
    bool pop(T& v) {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return !q.empty() || closed; });
        if (q.empty()) return false;
        v = std::move(q.front()); q.pop_front(); return true;
    }
    void close() { { std::lock_guard<std::mutex> l(m); closed = true; } cv.notify_all(); }
};
struct Pool {   // per-camera frame slots (the ring): a camera that finds none free drops the frame
    std::mutex m; std::vector<Frame*> free;
    Frame* get() { std::lock_guard<std::mutex> l(m); if (free.empty()) return nullptr; Frame* f = free.back(); free.pop_back(); return f; }
    void put(Frame* f) { std::lock_guard<std::mutex> l(m); free.push_back(f); }
};

// ------------------------------------------------------------------------------------------------------- ONNX Runtime (C API via dlopen)
static const OrtApi* g_ort = nullptr;
#define ORT_OK(expr) do { OrtStatus* s_ = (expr); if (s_) { std::fprintf(stderr, "ORT error: %s\n", g_ort->GetErrorMessage(s_)); std::exit(3); } } while (0)

struct Decoder {
    OrtSession* sess = nullptr; OrtMemoryInfo* mi = nullptr;
    std::vector<float> in[3]; std::vector<std::string> in_names; const char* out_names[2] = {"logits", "boxes"};
    OrtValue* vin[3] = {nullptr, nullptr, nullptr};
    int64_t shp[3][4] = {{1, 256, 80, 80}, {1, 256, 40, 40}, {1, 256, 20, 20}};
    void init(OrtEnv* env, const std::string& model, int seed) {
        OrtSessionOptions* so; ORT_OK(g_ort->CreateSessionOptions(&so));
        ORT_OK(g_ort->SetIntraOpNumThreads(so, 1)); ORT_OK(g_ort->SetInterOpNumThreads(so, 1));
        ORT_OK(g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
        ORT_OK(g_ort->CreateSession(env, model.c_str(), so, &sess));
        g_ort->ReleaseSessionOptions(so);
        OrtAllocator* al; ORT_OK(g_ort->GetAllocatorWithDefaultOptions(&al));
        size_t n; ORT_OK(g_ort->SessionGetInputCount(sess, &n));
        if (n != 3) { std::fprintf(stderr, "decoder must have 3 inputs, has %zu\n", n); std::exit(3); }
        for (size_t i = 0; i < n; i++) { char* nm; ORT_OK(g_ort->SessionGetInputName(sess, i, al, &nm)); in_names.push_back(nm); al->Free(al, nm); }
        ORT_OK(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
        std::mt19937 g(seed); std::normal_distribution<float> nd(0.f, 0.5f);
        for (int i = 0; i < 3; i++) {
            size_t cnt = 1; for (int d = 0; d < 4; d++) cnt *= shp[i][d];
            in[i].resize(cnt); for (auto& v : in[i]) v = nd(g);
            ORT_OK(g_ort->CreateTensorWithDataAsOrtValue(mi, in[i].data(), cnt * sizeof(float), shp[i], 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vin[i]));
        }
    }
    // returns number of detections above thr
    int run(double thr) {
        const char* names[3] = {in_names[0].c_str(), in_names[1].c_str(), in_names[2].c_str()};
        OrtValue* out[2] = {nullptr, nullptr};
        ORT_OK(g_ort->Run(sess, nullptr, names, vin, 3, out_names, 2, out));
        float *lg, *bx; ORT_OK(g_ort->GetTensorMutableData(out[0], (void**)&lg)); ORT_OK(g_ort->GetTensorMutableData(out[1], (void**)&bx));
        int cnt = 0;
        for (int q = 0; q < 300; q++) {
            float best = -1e30f; for (int c = 0; c < 80; c++) best = std::max(best, lg[q * 80 + c]);
            if (1.f / (1.f + std::exp(-best)) > thr) { cnt++; volatile float sink = bx[q * 4] + bx[q * 4 + 1] + bx[q * 4 + 2] + bx[q * 4 + 3]; (void)sink; }
        }
        g_ort->ReleaseValue(out[0]); g_ort->ReleaseValue(out[1]);
        return cnt;
    }
};

// ------------------------------------------------------------------------------------------------------- ingest
struct Geo { int nw = 0, nh = 0, top = 0, left = 0, sw = 0, sh = 0; };
static Geo make_geo(int w, int h) {
    Geo g; double r = std::min((double)SIZE / h, (double)SIZE / w);
    g.nh = std::max((int)std::lround(h * r), 1); g.nw = std::max((int)std::lround(w * r), 1);
    g.top = (SIZE - g.nh) / 2; g.left = (SIZE - g.nw) / 2; g.sw = w; g.sh = h; return g;
}
// rgb: nw x nh x 3 (stride bytes) already resized -> centred in the FP16 planar tensor
static void to_fp16_planar(const uint8_t* rgb, int stride, const Geo& g, uint16_t* x) {
    uint16_t *R = x, *G = x + PLANE, *B = x + 2 * PLANE;
    for (int y = 0; y < g.nh; y++) {
        const uint8_t* s = rgb + (size_t)y * stride; size_t o = (size_t)(g.top + y) * SIZE + g.left;
        for (int i = 0; i < g.nw; i++) { R[o + i] = LUT[s[3 * i]]; G[o + i] = LUT[s[3 * i + 1]]; B[o + i] = LUT[s[3 * i + 2]]; }
    }
}

struct Shared {   // one measurement step
    const Opt* o; int N; std::atomic<bool> stop{false}, measuring{false}; std::atomic<double> t_end{1e30}, t_meas{1e30};   // window [t_meas, t_end) by capture time; closed until set
    std::vector<std::unique_ptr<Pool>> pools; std::vector<std::unique_ptr<Frame>> frames;
    std::vector<std::unique_ptr<Queue<Frame*>>> card_q; Queue<Frame*> dec_q;
    std::vector<std::atomic<long>> captured, dropped, done;
    std::vector<std::vector<double>> lat;   // per decoder thread, ms
    std::vector<std::vector<double>> prep;  // per camera, ms
    std::atomic<long> dets{0};
    std::mutex prep_m;
};

static void submit(Shared& S, int cam, Frame* f, double prep_ms) {
    f->cam = cam; f->card = cam % S.o->cards; f->prep_ms = prep_ms; f->t_cap = now_s();
    if (S.measuring) { S.captured[cam]++; }
    S.card_q[f->card]->push(f);
}

static void camera_thread(Shared* Sp, int cam, std::string url) {
    Shared& S = *Sp; const Opt& o = *S.o; double period = 1.0 / o.fps, next = now_s();
    auto sample_due = [&]() { double t = now_s(); if (t < next) return false; next += period; if (next < t - period) next = t; return true; };
    auto take = [&]() -> Frame* {
        Frame* f = S.pools[cam]->get();
        if (!f && S.measuring) S.dropped[cam]++;
        return f;
    };
#ifdef CAMCORE_LIBAV
    if (!url.empty()) {
        std::vector<uint8_t> rgb; Geo geo; SwsContext* sws = nullptr;
        while (!S.stop) {
            AVFormatContext* fc = avformat_alloc_context();
            fc->interrupt_callback.callback = [](void* p) -> int { return ((std::atomic<bool>*)p)->load() ? 1 : 0; };
            fc->interrupt_callback.opaque = &S.stop;
            AVDictionary* d = nullptr; av_dict_set(&d, "rtsp_transport", "tcp", 0); av_dict_set(&d, "stimeout", "15000000", 0); av_dict_set(&d, "timeout", "15000000", 0);
            int rc = avformat_open_input(&fc, url.c_str(), nullptr, &d); av_dict_free(&d);
            if (rc < 0 || avformat_find_stream_info(fc, nullptr) < 0) { if (fc) avformat_close_input(&fc); std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }
            int vi = -1; for (unsigned i = 0; i < fc->nb_streams; i++) if (fc->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) { vi = (int)i; break; }
            auto codec = vi >= 0 ? avcodec_find_decoder(fc->streams[vi]->codecpar->codec_id) : nullptr;
            AVCodecContext* cc = codec ? avcodec_alloc_context3(codec) : nullptr;
            if (!cc || avcodec_parameters_to_context(cc, fc->streams[vi]->codecpar) < 0) { avformat_close_input(&fc); std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }
            cc->thread_count = 1;
            if (avcodec_open2(cc, codec, nullptr) < 0) { avcodec_free_context(&cc); avformat_close_input(&fc); std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }
            AVPacket* pkt = av_packet_alloc(); AVFrame* fr = av_frame_alloc();
            while (!S.stop && av_read_frame(fc, pkt) >= 0) {
                if (pkt->stream_index == vi && avcodec_send_packet(cc, pkt) >= 0) {
                    while (!S.stop && avcodec_receive_frame(cc, fr) >= 0) {
                        if (!sample_due()) continue;
                        Frame* f = take(); if (!f) continue;
                        double t0 = now_s();
                        if (fr->width != geo.sw || fr->height != geo.sh || !sws) {
                            geo = make_geo(fr->width, fr->height); rgb.assign((size_t)geo.nw * geo.nh * 3, 0);
                            sws = sws_getCachedContext(sws, fr->width, fr->height, (AVPixelFormat)fr->format, geo.nw, geo.nh, AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
                            std::fill(f->x.begin(), f->x.end(), LUT[114]);
                        }
                        uint8_t* dst[1] = {rgb.data()}; int ds[1] = {geo.nw * 3};
                        sws_scale(sws, fr->data, fr->linesize, 0, fr->height, dst, ds);
                        to_fp16_planar(rgb.data(), geo.nw * 3, geo, f->x.data());
                        submit(S, cam, f, (now_s() - t0) * 1000);
                    }
                }
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt); av_frame_free(&fr); avcodec_free_context(&cc); avformat_close_input(&fc);
        }
        if (sws) sws_freeContext(sws);
        return;
    }
#endif
    // synthetic source: a 1280x720 test pattern at src_fps (no decode cost: only for development without libav / cameras)
    {
        Geo geo = make_geo(1280, 720); std::vector<uint8_t> rgb((size_t)geo.nw * geo.nh * 3);
        for (size_t i = 0; i < rgb.size(); i++) rgb[i] = (uint8_t)(i * 7 + cam);
        double nxt = now_s();
        while (!S.stop) {
            nxt += 1.0 / o.src_fps; double w = nxt - now_s(); if (w > 0) std::this_thread::sleep_for(std::chrono::duration<double>(w));
            if (!sample_due()) continue;
            Frame* f = take(); if (!f) continue;
            double t0 = now_s(); to_fp16_planar(rgb.data(), geo.nw * 3, geo, f->x.data()); submit(S, cam, f, (now_s() - t0) * 1000);
        }
    }
}

static void card_thread(Shared* Sp, int card) {   // modelled Spyre card: serial, one frame at a time
    Shared& S = *Sp; Frame* f;
    while (S.card_q[card]->pop(f)) {
        // device_ms is the WHOLE encoder call as the Python card worker sees it (Spyre A + CPU AIFI + Spyre C), so the CPU burn is part of it
        double aifi = std::min(S.o->aifi_ms, S.o->device_ms);
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(S.o->device_ms - aifi));
        if (aifi > 0) { double e = now_s() + aifi / 1000.0; volatile double a = 1; while (now_s() < e) a = a * 1.0000001 + 1e-9; }
        S.dec_q.push(f);
    }
}

static void decoder_thread(Shared* Sp, int idx, Decoder* dec) {
    Shared& S = *Sp; Frame* f;
    while (S.dec_q.pop(f)) {
        int n = dec->run(S.o->thr);
        double t = now_s();
        // counted by capture time, so frames still in flight when the window closes are not lost
        if (f->t_cap >= S.t_meas.load() && f->t_cap < S.t_end.load()) { S.lat[idx].push_back((t - f->t_cap) * 1000); S.done[f->cam]++; S.dets += n; }
        S.pools[f->cam]->put(f);
    }
}

// ------------------------------------------------------------------------------------------------------- measurement
static long read_purr() {
    std::ifstream f("/proc/ppc64/lparcfg"); std::string l;
    while (std::getline(f, l)) if (l.rfind("purr=", 0) == 0) return std::atol(l.c_str() + 5);
    return -1;
}
static long read_timebase() {
    std::ifstream f("/proc/cpuinfo"); std::string l;   // "timebase : 512000000" (same source as bench_server.py)
    while (std::getline(f, l)) if (l.rfind("timebase", 0) == 0) { auto p = l.find(':'); if (p != std::string::npos) return std::atol(l.c_str() + p + 1); }
    return -1;
}
static double cpu_seconds() { rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }

static bool run_step(const Opt& o, int N, const std::vector<std::string>& urls, std::vector<Decoder>& decs) {
    Shared S; S.o = &o; S.N = N;
    S.captured = std::vector<std::atomic<long>>(N); S.dropped = std::vector<std::atomic<long>>(N); S.done = std::vector<std::atomic<long>>(N);
    for (int c = 0; c < N; c++) { S.captured[c] = 0; S.dropped[c] = 0; S.done[c] = 0; }
    S.lat.resize(decs.size()); S.pools.resize(N);
    for (int c = 0; c < N; c++) {
        S.pools[c] = std::make_unique<Pool>();
        for (int k = 0; k < o.slots; k++) { S.frames.push_back(std::make_unique<Frame>()); S.pools[c]->free.push_back(S.frames.back().get()); }
    }
    for (int c = 0; c < o.cards; c++) S.card_q.push_back(std::make_unique<Queue<Frame*>>());
    std::vector<std::thread> th;
    for (size_t i = 0; i < decs.size(); i++) th.emplace_back(decoder_thread, &S, (int)i, &decs[i]);
    for (int c = 0; c < o.cards; c++) th.emplace_back(card_thread, &S, c);
    std::vector<std::thread> cams;
    for (int c = 0; c < N; c++) {
        cams.emplace_back(camera_thread, &S, c, urls.empty() ? std::string() : urls[c % urls.size()]);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(o.warmup));
    S.t_meas = now_s(); S.measuring = true;
    double cpu0 = cpu_seconds(), t0 = S.t_meas.load(); long p0 = read_purr();
    std::this_thread::sleep_for(std::chrono::duration<double>(o.seconds));
    double cpu1 = cpu_seconds(), t1 = now_s(); long p1 = read_purr(); S.t_end = t1; S.measuring = false;
    S.stop = true;
    for (auto& t : cams) t.join();
    for (auto& q : S.card_q) q->close();
    // frames still queued in cards drain into dec_q; close dec_q after the card threads end
    for (int i = 0; i < o.cards; i++) th[decs.size() + i].join();
    S.dec_q.close();
    for (size_t i = 0; i < decs.size(); i++) th[i].join();
    std::vector<double> all; for (auto& v : S.lat) all.insert(all.end(), v.begin(), v.end());
    long done = 0, drops = 0, caps = 0; for (int c = 0; c < N; c++) { done += S.done[c]; drops += S.dropped[c]; caps += S.captured[c]; }
    double wall = t1 - t0, target = N * o.fps, fps = done / wall;
    double p50 = pct(all, 50), p95 = pct(all, 95), p99 = pct(all, 99);
    long tb = read_timebase(); double phys = (p0 >= 0 && p1 >= 0 && tb > 0) ? (double)(p1 - p0) / wall / tb : -1;
    int bad = 0; for (int c = 0; c < N; c++) if (S.done[c] / wall < 0.95 * o.fps) bad++;
    bool ok = fps >= 0.95 * target && p95 <= o.sla_ms && (double)drops / std::max(1L, caps + drops) <= o.max_drop && bad == 0;
    std::printf("\n== %d cameras @ %.1f fps ==\n  processed %.1f / target %.1f fps (%.1f%%), drops %ld, dets/s %.0f\n", N, o.fps, fps, target, 100.0 * fps / target, drops, S.dets.load() / wall);
    std::printf("  e2e latency ms p50/p95/p99 = %.1f/%.1f/%.1f\n", p50, p95, p99);
    std::printf("  cpu busy %.2f logical CPU-s/s", (cpu1 - cpu0) / wall);
    if (phys >= 0) std::printf(", physical cores consumed (PURR): %.2f", phys);
    std::printf("\n  SLA: %d/%d cameras at >=95%% of target -> %s\n", N - bad, N, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

// ------------------------------------------------------------------------------------------------------- main
int main(int argc, char** argv) {
    Opt o;
    auto need = [&](int& i) -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(2); } return argv[++i]; };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--rtsp-file") o.rtsp_file = need(i);
        else if (a == "--model") o.model = need(i);
        else if (a == "--ort") o.ort = need(i);
        else if (a == "--fps") o.fps = std::atof(need(i));
        else if (a == "--seconds") o.seconds = std::atof(need(i));
        else if (a == "--warmup") o.warmup = std::atof(need(i));
        else if (a == "--cards") o.cards = std::atoi(need(i));
        else if (a == "--device-ms") o.device_ms = std::atof(need(i));
        else if (a == "--aifi-ms") o.aifi_ms = std::atof(need(i));
        else if (a == "--dec-threads") o.dec_threads = std::atoi(need(i));
        else if (a == "--slots") o.slots = std::atoi(need(i));
        else if (a == "--sla-ms") o.sla_ms = std::atof(need(i));
        else if (a == "--src-fps") o.src_fps = std::atof(need(i));
        else if (a == "--sweep") { o.sweep.clear(); while (i + 1 < argc && argv[i + 1][0] != '-') o.sweep.push_back(std::atoi(argv[++i])); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    init_lut();
    std::vector<std::string> urls;
    if (!o.rtsp_file.empty()) {
#ifdef CAMCORE_LIBAV
        urls = load_urls(o.rtsp_file);
        std::printf("[camcore] %zu real camera(s); camera i uses stream i mod %zu\n", urls.size(), urls.size());
#else
        std::fprintf(stderr, "built without libav: --rtsp-file unavailable, using the synthetic source\n");
#endif
    } else std::printf("[camcore] SYNTHETIC frame source (no decode cost): development only\n");
#ifdef CAMCORE_LIBAV
    av_log_set_level(AV_LOG_ERROR);
#endif
    void* h = dlopen(o.ort.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "cannot load %s: %s\n", o.ort.c_str(), dlerror()); return 3; }
    auto getbase = (const OrtApiBase* (*)())dlsym(h, "OrtGetApiBase");
    if (!getbase) { std::fprintf(stderr, "OrtGetApiBase not found\n"); return 3; }
    g_ort = getbase()->GetApi(ORT_API_VERSION);
    if (!g_ort) { std::fprintf(stderr, "this onnxruntime does not support API %d (it reports %s)\n", ORT_API_VERSION, getbase()->GetVersionString()); return 3; }
    OrtEnv* env; ORT_OK(g_ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "camcore", &env));
    std::printf("[camcore] onnxruntime %s, %d decoder thread(s), %d modelled card(s) at %.1f ms (+%.1f ms CPU AIFI/glue)%s\n", getbase()->GetVersionString(), o.dec_threads, o.cards,
                o.device_ms, o.aifi_ms, o.aifi_ms > 0 ? "" : "  [AIFI/glue CPU cost NOT included]");
    std::vector<Decoder> decs(o.dec_threads);
    for (int i = 0; i < o.dec_threads; i++) { decs[i].init(env, o.model, i); decs[i].run(o.thr); }   // one warm-up run each
    bool last = true;
    for (int n : o.sweep) last = run_step(o, n, urls, decs);
    (void)last;
    return 0;
}
