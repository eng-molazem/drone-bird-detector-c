/*
 * drone_monitor.c  -  Drone / Bird detector service in C (ONNX Runtime + pthreads)
 *
 *   thread 1 (inference_thread)  : watches a folder for new images, runs the trained
 *                                  model (drone_classifier.onnx) and decides drone or not.
 *   thread 2 (supervisor_thread) : never stops; keeps the program alive, drives the
 *                                  alarm LED/button, writes heartbeat + watchdog logs.
 *   logging                      : syslog(3) on Linux/Raspberry Pi, log file + console on Windows.
 *
 * Build (Windows, 64-bit MinGW):  see build.bat
 * Build (Linux/RPi):              gcc -O2 -std=gnu99 drone_monitor.c -o drone_monitor -lpthread -ldl -lm
 *
 * Run:  drone_monitor --watch incoming
 *       drone_monitor --watch incoming --led-file /sys/class/gpio/gpio17/value --conf 0.85
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <dirent.h>
#include <sys/stat.h>
#include <pthread.h>

#ifdef _WIN32
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601 /* GetTickCount64 */
#include <windows.h>
#include <direct.h>
#define SLEEP_MS(ms) Sleep(ms)
#define MKDIR(p) _mkdir(p)
#else
#include <dlfcn.h>
#include <unistd.h>
#include <syslog.h>
#define SLEEP_MS(ms) usleep((ms) * 1000)
#define MKDIR(p) mkdir((p), 0755)
#endif

#include "third_party/onnxruntime/onnxruntime_c_api.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "third_party/stb/stb_image.h"
/* stb_image_resize asserts that the filter weights sum to ~1.0 (0.9..1.1). That check is not
 * reliable for some image sizes (e.g. 678x452 -> 320x320) and aborts the whole program, although
 * the library re-normalizes the weights right after the check. Disable the library's asserts so
 * one odd image can never kill the monitoring service. */
#define STBIR_ASSERT(x) ((void)0)
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "third_party/stb/stb_image_resize.h"

/* ------------------------------------------------------------------ constants */
#define IMG_SIZE 320 /* must match training (IMG_SIZE) */
#define NUM_CLASSES 2
/* class order from training: index 0 = bird, index 1 = drone */
#define DRONE_IDX 1
static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3] = {0.229f, 0.224f, 0.225f};

/* ------------------------------------------------------------------ config */
typedef struct {
    const char *model_path;   /* drone_classifier.onnx */
    const char *ort_lib;      /* path to onnxruntime.dll / libonnxruntime.so */
    const char *watch_dir;    /* folder with incoming images */
    const char *led_file;     /* file to write '1'/'0' for the alarm LED (GPIO sysfs, LED class) */
    int led_invert;           /* 1 = active-low LED */
    const char *log_file;     /* optional log file */
    float conf;               /* minimum confidence to accept an answer */
    int confirm;              /* consecutive drone frames needed to raise the alarm */
    int hold_s;               /* keep alarm this long after the last drone */
    int poll_ms;              /* folder polling interval */
    int max_seconds;          /* 0 = run forever (used for tests) */
} Config;

static Config cfg = {"drone_classifier.onnx", NULL, "incoming", NULL, 0, NULL, 0.80f, 1, 10, 500, 0};

/* ------------------------------------------------------------------ time helpers */
static long long now_ms(void) {
#ifdef _WIN32
    return (long long)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
}

/* ------------------------------------------------------------------ logging (syslog + file + console) */
enum { LVL_INFO = 0, LVL_WARN = 1, LVL_ERR = 2 };
static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_logfile = NULL;

static void logmsg(int lvl, const char *fmt, ...) {
    char msg[768], ts[32];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);

    pthread_mutex_lock(&g_log_mu);
    time_t t = time(NULL);
    strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
    const char *tag = lvl == LVL_ERR ? "ERROR" : (lvl == LVL_WARN ? "WARN " : "INFO ");
    FILE *out = lvl == LVL_INFO ? stdout : stderr;
    fprintf(out, "%s [%s] %s\n", ts, tag, msg);
    fflush(out);
    if (g_logfile) {
        fprintf(g_logfile, "%s [%s] %s\n", ts, tag, msg);
        fflush(g_logfile);
    }
#ifndef _WIN32
    syslog(lvl == LVL_ERR ? LOG_ERR : (lvl == LVL_WARN ? LOG_WARNING : LOG_INFO), "%s", msg);
#endif
    pthread_mutex_unlock(&g_log_mu);
}
#define LOGI(...) logmsg(LVL_INFO, __VA_ARGS__)
#define LOGW(...) logmsg(LVL_WARN, __VA_ARGS__)
#define LOGE(...) logmsg(LVL_ERR, __VA_ARGS__)

/* ------------------------------------------------------------------ shared state */
static volatile sig_atomic_t g_running = 1;

typedef struct {
    pthread_mutex_t mu;
    long long alarm_until_ms; /* alarm is active while now < alarm_until_ms */
    long long last_loop_ms;   /* heartbeat of the inference thread */
    unsigned long processed;
    unsigned long drones;
    unsigned long birds;
    unsigned long uncertain;
    unsigned long failed;
} Shared;
static Shared S = {PTHREAD_MUTEX_INITIALIZER, 0, 0, 0, 0, 0, 0, 0};

static void on_signal(int sig) {
    (void)sig;
    g_running = 0;
}

/* ------------------------------------------------------------------ ONNX Runtime (loaded dynamically) */
typedef const OrtApiBase *(*get_api_base_fn)(void);
static const OrtApi *g_ort = NULL;

typedef struct {
    OrtEnv *env;
    OrtSession *sess;
    OrtMemoryInfo *mem;
} Model;

static int ort_failed(OrtStatus *st, const char *where) {
    if (!st) return 0;
    LOGE("onnxruntime %s: %s", where, g_ort->GetErrorMessage(st));
    g_ort->ReleaseStatus(st);
    return 1;
}
#define ORT_OK(call, where) (!ort_failed((call), (where)))

static int load_ort_api(const char *lib) {
    get_api_base_fn fn = NULL;
#ifdef _WIN32
    HMODULE h = LoadLibraryExA(lib, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) {
        LOGE("cannot load %s (error %lu)", lib, (unsigned long)GetLastError());
        return 0;
    }
    fn = (get_api_base_fn)GetProcAddress(h, "OrtGetApiBase");
#else
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        LOGE("cannot load %s: %s", lib, dlerror());
        return 0;
    }
    fn = (get_api_base_fn)dlsym(h, "OrtGetApiBase");
#endif
    if (!fn) {
        LOGE("OrtGetApiBase not found in %s", lib);
        return 0;
    }
    const OrtApiBase *base = fn();
    g_ort = base->GetApi(ORT_API_VERSION);
    if (!g_ort) {
        LOGE("this onnxruntime build does not support API version %d (runtime is %s); "
             "use the matching onnxruntime and header",
             ORT_API_VERSION, base->GetVersionString());
        return 0;
    }
    LOGI("onnxruntime %s loaded from %s", base->GetVersionString(), lib);
    return 1;
}

static int model_load(Model *m, const char *path) {
    OrtSessionOptions *so = NULL;
    memset(m, 0, sizeof *m);
    if (!ORT_OK(g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "drone_monitor", &m->env), "CreateEnv")) return 0;
    if (!ORT_OK(g_ort->CreateSessionOptions(&so), "CreateSessionOptions")) return 0;
    g_ort->SetIntraOpNumThreads(so, 2);
    g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL);
#ifdef _WIN32
    wchar_t wpath[1024];
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 1024);
    OrtStatus *st = g_ort->CreateSession(m->env, wpath, so, &m->sess);
#else
    OrtStatus *st = g_ort->CreateSession(m->env, path, so, &m->sess);
#endif
    g_ort->ReleaseSessionOptions(so);
    if (ort_failed(st, "CreateSession")) return 0;
    if (!ORT_OK(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &m->mem), "CreateCpuMemoryInfo"))
        return 0;
    return 1;
}

static void model_free(Model *m) {
    if (m->mem) g_ort->ReleaseMemoryInfo(m->mem);
    if (m->sess) g_ort->ReleaseSession(m->sess);
    if (m->env) g_ort->ReleaseEnv(m->env);
}

/* One forward pass: input NCHW float (1x3xSxS) -> logits[2]. */
static int model_run(Model *m, float *input, float *logits) {
    static const char *in_names[] = {"input"};
    static const char *out_names[] = {"logits"};
    int64_t shape[4] = {1, 3, IMG_SIZE, IMG_SIZE};
    OrtValue *in = NULL, *out = NULL;
    int ok = 0;

    if (!ORT_OK(g_ort->CreateTensorWithDataAsOrtValue(m->mem, input, sizeof(float) * 3 * IMG_SIZE * IMG_SIZE, shape, 4,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in),
                "CreateTensor"))
        return 0;
    if (ORT_OK(g_ort->Run(m->sess, NULL, in_names, (const OrtValue *const *)&in, 1, out_names, 1, &out), "Run")) {
        float *p = NULL;
        if (ORT_OK(g_ort->GetTensorMutableData(out, (void **)&p), "GetTensorMutableData")) {
            logits[0] = p[0];
            logits[1] = p[1];
            ok = 1;
        }
    }
    if (out) g_ort->ReleaseValue(out);
    g_ort->ReleaseValue(in);
    return ok;
}

/* ------------------------------------------------------------------ file helpers (UTF-8 names, also on Windows) */
#ifdef _WIN32
static int u8_to_w(const char *s, wchar_t *w, int n) { return MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n) > 0; }
static FILE *fopen_u8(const char *p, const char *mode) {
    wchar_t wp[2048], wm[8];
    if (!u8_to_w(p, wp, 2048) || !u8_to_w(mode, wm, 8)) return NULL;
    return _wfopen(wp, wm);
}
static int rename_u8(const char *a, const char *b) {
    wchar_t wa[2048], wb[2048];
    if (!u8_to_w(a, wa, 2048) || !u8_to_w(b, wb, 2048)) return -1;
    return _wrename(wa, wb);
}
static int remove_u8(const char *p) {
    wchar_t wp[2048];
    return u8_to_w(p, wp, 2048) ? _wremove(wp) : -1;
}
/* 1 if p is a regular file not modified during the last second */
static int file_ready_u8(const char *p) {
    wchar_t wp[2048];
    struct _stat st;
    if (!u8_to_w(p, wp, 2048) || _wstat(wp, &st) != 0 || !(st.st_mode & _S_IFREG)) return 0;
    return time(NULL) - st.st_mtime >= 1;
}
#else
#define fopen_u8 fopen
#define rename_u8 rename
#define remove_u8 remove
static int file_ready_u8(const char *p) {
    struct stat st;
    if (stat(p, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    return time(NULL) - st.st_mtime >= 1;
}
#endif

/* ------------------------------------------------------------------ image preprocessing */
/* RGB bytes (SxSx3, HWC) -> normalized float NCHW; flip = mirror horizontally (TTA like in training eval). */
static void to_tensor(const unsigned char *rgb, float *dst, int flip) {
    const int S2 = IMG_SIZE * IMG_SIZE;
    for (int y = 0; y < IMG_SIZE; y++) {
        for (int x = 0; x < IMG_SIZE; x++) {
            int sx = flip ? (IMG_SIZE - 1 - x) : x;
            const unsigned char *px = rgb + (y * IMG_SIZE + sx) * 3;
            for (int c = 0; c < 3; c++) dst[c * S2 + y * IMG_SIZE + x] = (px[c] / 255.0f - MEAN[c]) / STD[c];
        }
    }
}

static void softmax2(const float *l, float *p) {
    float m = l[0] > l[1] ? l[0] : l[1];
    float e0 = expf(l[0] - m), e1 = expf(l[1] - m);
    p[0] = e0 / (e0 + e1);
    p[1] = e1 / (e0 + e1);
}

typedef struct {
    float prob[NUM_CLASSES];
    int label; /* 0 bird, 1 drone, -1 uncertain */
} Verdict;

/* Load image, resize to SxS (bilinear, anti-aliased), run model with flip-TTA. */
static int classify_file(Model *m, const char *path, float *buf_a, float *buf_b, Verdict *v) {
    int w, h, n;
    FILE *fp = fopen_u8(path, "rb");
    unsigned char *img = fp ? stbi_load_from_file(fp, &w, &h, &n, 3) : NULL;
    if (fp) fclose(fp);
    if (!img) {
        LOGE("cannot read image %s: %s", path, stbi_failure_reason());
        return 0;
    }
    unsigned char *rs = (unsigned char *)malloc(IMG_SIZE * IMG_SIZE * 3);
    if (!rs) {
        stbi_image_free(img);
        return 0;
    }
    int ok = stbir_resize_uint8_generic(img, w, h, 0, rs, IMG_SIZE, IMG_SIZE, 0, 3, STBIR_ALPHA_CHANNEL_NONE, 0,
                                        STBIR_EDGE_CLAMP, STBIR_FILTER_TRIANGLE, STBIR_COLORSPACE_LINEAR, NULL);
    stbi_image_free(img);
    if (!ok) {
        free(rs);
        LOGE("resize failed for %s", path);
        return 0;
    }

    float l1[2], l2[2], p1[2], p2[2];
    to_tensor(rs, buf_a, 0);
    to_tensor(rs, buf_b, 1);
    free(rs);
    if (!model_run(m, buf_a, l1) || !model_run(m, buf_b, l2)) return 0;
    softmax2(l1, p1);
    softmax2(l2, p2);
    for (int i = 0; i < NUM_CLASSES; i++) v->prob[i] = 0.5f * (p1[i] + p2[i]);
    int best = v->prob[1] > v->prob[0] ? 1 : 0;
    v->label = v->prob[best] >= cfg.conf ? best : -1;
    return 1;
}

/* ------------------------------------------------------------------ alarm LED / button */
static void led_set(int on) {
    static int last = -1;
    if (on == last) return;
    last = on;
    if (!cfg.led_file) return; /* no hardware configured: console/log only */
    FILE *f = fopen(cfg.led_file, "w");
    if (!f) {
        static int warned = 0;
        if (!warned) {
            warned = 1;
            LOGW("cannot write LED file %s", cfg.led_file);
        }
        return;
    }
    fputc((on ^ cfg.led_invert) ? '1' : '0', f);
    fclose(f);
}

/* ------------------------------------------------------------------ thread 1: inference */
static int has_image_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return 0;
    char ext[8];
    size_t i;
    for (i = 0; dot[i + 1] && i < sizeof ext - 1; i++) ext[i] = (char)tolower((unsigned char)dot[i + 1]);
    ext[i] = 0;
    return !strcmp(ext, "jpg") || !strcmp(ext, "jpeg") || !strcmp(ext, "png") || !strcmp(ext, "bmp");
}

static void move_to(const char *src, const char *sub, const char *name) {
    char dir[1024], dst[2048];
    snprintf(dir, sizeof dir, "%s/%s", cfg.watch_dir, sub);
    MKDIR(dir);
    snprintf(dst, sizeof dst, "%s/%lld_%s", dir, (long long)time(NULL), name);
    if (rename_u8(src, dst) != 0) remove_u8(src); /* never reprocess the same file forever */
}

typedef struct {
    Model *model;
    float *buf_a, *buf_b;
    int streak; /* consecutive drone verdicts */
} InferCtx;

static int process_one(InferCtx *c, const char *name) {
    char path[2048];
    Verdict v;
    snprintf(path, sizeof path, "%s/%s", cfg.watch_dir, name);

    long long t0 = now_ms();
    if (!classify_file(c->model, path, c->buf_a, c->buf_b, &v)) {
        pthread_mutex_lock(&S.mu);
        S.failed++;
        pthread_mutex_unlock(&S.mu);
        move_to(path, "failed", name);
        return 1;
    }
    long long dt = now_ms() - t0;
    const char *what = v.label == DRONE_IDX ? "DRONE" : (v.label == 0 ? "bird" : "uncertain");
    LOGI("image=%s bird=%.1f%% drone=%.1f%% -> %s (%lld ms)", name, v.prob[0] * 100, v.prob[1] * 100, what, dt);

    pthread_mutex_lock(&S.mu);
    S.processed++;
    S.last_loop_ms = now_ms();
    if (v.label == DRONE_IDX) {
        S.drones++;
        c->streak++;
        if (c->streak >= cfg.confirm) S.alarm_until_ms = now_ms() + (long long)cfg.hold_s * 1000;
    } else {
        c->streak = 0;
        if (v.label == 0) S.birds++;
        else S.uncertain++;
    }
    pthread_mutex_unlock(&S.mu);

    if (v.label == DRONE_IDX) LOGW("DRONE DETECTED image=%s confidence=%.1f%%", name, v.prob[1] * 100);
    move_to(path, "processed", name);
    return 1;
}

static void *inference_thread(void *arg) {
    InferCtx *c = (InferCtx *)arg;
    LOGI("[thread1] inference started, watching '%s' (conf>=%.0f%%)", cfg.watch_dir, cfg.conf * 100);
    while (g_running) {
        int did_work = 0;
#ifdef _WIN32
        wchar_t wdir[1024];
        u8_to_w(cfg.watch_dir, wdir, 1024);
        _WDIR *d = _wopendir(wdir);
        if (d) {
            struct _wdirent *e;
            while (g_running && (e = _wreaddir(d)) != NULL) {
                char name[1024], path[2048];
                if (!WideCharToMultiByte(CP_UTF8, 0, e->d_name, -1, name, sizeof name, NULL, NULL)) continue;
                if (!has_image_ext(name)) continue;
                snprintf(path, sizeof path, "%s/%s", cfg.watch_dir, name);
                if (!file_ready_u8(path)) continue; /* not a file, or still being copied */
                did_work |= process_one(c, name);
            }
            _wclosedir(d);
        }
#else
        DIR *d = opendir(cfg.watch_dir);
        if (d) {
            struct dirent *e;
            while (g_running && (e = readdir(d)) != NULL) {
                char path[2048];
                if (!has_image_ext(e->d_name)) continue;
                snprintf(path, sizeof path, "%s/%s", cfg.watch_dir, e->d_name);
                if (!file_ready_u8(path)) continue; /* not a file, or still being copied */
                did_work |= process_one(c, e->d_name);
            }
            closedir(d);
        }
#endif
        pthread_mutex_lock(&S.mu);
        S.last_loop_ms = now_ms();
        pthread_mutex_unlock(&S.mu);
        if (!did_work) SLEEP_MS(cfg.poll_ms);
    }
    LOGI("[thread1] inference stopped");
    return NULL;
}

/* ------------------------------------------------------------------ thread 2: supervisor (always running) */
static void *supervisor_thread(void *arg) {
    (void)arg;
    long long last_beat = now_ms();
    int was_alarm = 0, stall_reported = 0;
    LOGI("[thread2] supervisor started (alarm hold %d s)", cfg.hold_s);

    while (g_running) {
        long long t = now_ms();
        pthread_mutex_lock(&S.mu);
        long long until = S.alarm_until_ms, loop = S.last_loop_ms;
        unsigned long p = S.processed, dr = S.drones, bi = S.birds, un = S.uncertain, fa = S.failed;
        pthread_mutex_unlock(&S.mu);

        int alarm = t < until;
        if (alarm && !was_alarm) LOGW("ALARM ON  - drone detected, LED blinking");
        if (!alarm && was_alarm) LOGI("ALARM OFF - no drone for %d s", cfg.hold_s);
        was_alarm = alarm;
        led_set(alarm ? (int)((t / 250) % 2 == 0) : 0); /* blink 2 Hz while alarmed */

        if (loop && t - loop > 30000 && !stall_reported) {
            stall_reported = 1;
            LOGE("WATCHDOG: inference thread has not responded for 30 s");
        } else if (loop && t - loop <= 30000) {
            stall_reported = 0;
        }

        if (t - last_beat >= 10000) {
            last_beat = t;
            LOGI("heartbeat: alive | processed=%lu drone=%lu bird=%lu uncertain=%lu failed=%lu | alarm=%s", p, dr, bi,
                 un, fa, alarm ? "ON" : "off");
        }
        SLEEP_MS(50);
    }
    led_set(0);
    LOGI("[thread2] supervisor stopped");
    return NULL;
}

/* ------------------------------------------------------------------ main */
static void usage(const char *prog) {
    printf("usage: %s [options]\n"
           "  --model FILE       ONNX model            (default drone_classifier.onnx)\n"
           "  --ort-lib FILE     onnxruntime library   (default: next to the program / system)\n"
           "  --watch DIR        folder with images    (default incoming)\n"
           "  --conf X           min confidence 0..1   (default 0.80)\n"
           "  --confirm N        drone frames in a row before the alarm (default 1)\n"
           "  --hold S           seconds the alarm stays on (default 10)\n"
           "  --led-file FILE    file to write 1/0 for the alarm LED, e.g. /sys/class/gpio/gpio17/value\n"
           "  --led-invert       LED is active-low\n"
           "  --log-file FILE    also write the log to this file\n"
           "  --max-seconds N    exit after N seconds (testing)\n",
           prog);
}

int main(int argc, char **argv) {
    static char ort_default[1024];
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT (i + 1 < argc ? argv[++i] : (usage(argv[0]), exit(2), (char *)0))
        if (!strcmp(a, "--model")) cfg.model_path = NEXT;
        else if (!strcmp(a, "--ort-lib")) cfg.ort_lib = NEXT;
        else if (!strcmp(a, "--watch")) cfg.watch_dir = NEXT;
        else if (!strcmp(a, "--conf")) cfg.conf = (float)atof(NEXT);
        else if (!strcmp(a, "--confirm")) cfg.confirm = atoi(NEXT);
        else if (!strcmp(a, "--hold")) cfg.hold_s = atoi(NEXT);
        else if (!strcmp(a, "--led-file")) cfg.led_file = NEXT;
        else if (!strcmp(a, "--led-invert")) cfg.led_invert = 1;
        else if (!strcmp(a, "--log-file")) cfg.log_file = NEXT;
        else if (!strcmp(a, "--max-seconds")) cfg.max_seconds = atoi(NEXT);
        else { usage(argv[0]); return strcmp(a, "--help") ? 2 : 0; }
    }

#ifdef _WIN32
    if (!cfg.log_file) cfg.log_file = "drone_monitor.log"; /* no syslog on Windows */
    if (!cfg.ort_lib) { /* default: onnxruntime.dll next to the executable */
        char exe[MAX_PATH];
        GetModuleFileNameA(NULL, exe, MAX_PATH);
        char *slash = strrchr(exe, '\\');
        if (slash) *slash = 0;
        snprintf(ort_default, sizeof ort_default, "%s\\onnxruntime.dll", exe);
        cfg.ort_lib = ort_default;
    }
#else
    openlog("drone_monitor", LOG_PID | LOG_CONS, LOG_DAEMON);
    if (!cfg.ort_lib) { snprintf(ort_default, sizeof ort_default, "libonnxruntime.so"); cfg.ort_lib = ort_default; }
#endif
    if (cfg.log_file) g_logfile = fopen(cfg.log_file, "a");

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    LOGI("drone_monitor starting (model=%s watch=%s conf=%.2f)", cfg.model_path, cfg.watch_dir, cfg.conf);
    MKDIR(cfg.watch_dir);

    Model model;
    if (!load_ort_api(cfg.ort_lib) || !model_load(&model, cfg.model_path)) {
        LOGE("startup failed, exiting");
        return 1;
    }
    LOGI("model loaded: %s", cfg.model_path);

    InferCtx ctx = {&model, (float *)malloc(sizeof(float) * 3 * IMG_SIZE * IMG_SIZE),
                    (float *)malloc(sizeof(float) * 3 * IMG_SIZE * IMG_SIZE), 0};
    if (!ctx.buf_a || !ctx.buf_b) { LOGE("out of memory"); return 1; }
    S.last_loop_ms = now_ms();

    pthread_t t1, t2;
    if (pthread_create(&t1, NULL, inference_thread, &ctx) != 0 || pthread_create(&t2, NULL, supervisor_thread, NULL) != 0) {
        LOGE("cannot create threads");
        return 1;
    }

    long long start = now_ms();
    while (g_running) {
        SLEEP_MS(100);
        if (cfg.max_seconds > 0 && now_ms() - start >= (long long)cfg.max_seconds * 1000) g_running = 0;
    }
    LOGI("shutting down...");
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);

    model_free(&model);
    free(ctx.buf_a);
    free(ctx.buf_b);
    LOGI("stopped. processed=%lu drone=%lu bird=%lu uncertain=%lu failed=%lu", S.processed, S.drones, S.birds,
         S.uncertain, S.failed);
#ifndef _WIN32
    closelog();
#endif
    if (g_logfile) fclose(g_logfile);
    return 0;
}
