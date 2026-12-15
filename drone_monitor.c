/*
 * drone_monitor.c  -  Drone / Bird detector service in C (ONNX Runtime + pthreads)
 *
 *   thread 1 (inference_thread)  : takes the newest camera frame (or watches a folder of images),
 *                                  runs the model (drone_yolov5s.onnx), decides drone or not.
 *   thread 2 (supervisor_thread) : never stops; keeps the program alive, drives the alarm
 *                                  (siren + LED/button), writes heartbeat + watchdog logs.
 *   capture thread (camera mode) : reads the camera continuously so the live preview stays smooth.
 *   main thread                  : shows the live preview window (Windows).
 *   logging                      : syslog(3) on Linux/Raspberry Pi, log file + console on Windows.
 *
 * Camera mode (default): when a drone is confirmed in --confirm consecutive frames the program
 * saves a snapshot, fires the alarm (siren + LED) for --alarm-seconds and then CLOSES (exit code 10).
 *
 * The model may have 2 classes (bird, drone) or 3 classes (bird, drone, other); the number is read
 * from the model. Only "drone" raises the alarm.
 *
 * Build (Windows, 64-bit MinGW):  see build.bat
 * Build (Linux/RPi, folder mode): gcc -O2 -std=gnu99 drone_monitor.c -o drone_monitor -lpthread -ldl -lm
 *
 * Run:  drone_monitor                       (camera 0, with preview window)
 *       drone_monitor --list-cameras
 *       drone_monitor --record data/other   (save camera frames to a folder, to collect training data)
 *       drone_monitor --watch incoming      (folder mode)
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
#define COBJMACROS
#include <objbase.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#ifndef MF_VERSION
#define MF_VERSION 0x00020070
#endif
/* The MinGW headers shipped with TDM-GCC 4.9 lack these (all are public Windows SDK values). */
HRESULT WINAPI MFCreateAttributes(IMFAttributes **ppMFAttributes, UINT32 cInitialSize);
typedef HRESULT(WINAPI *PFN_MFEnumDeviceSources)(IMFAttributes *, IMFActivate ***, UINT32 *); /* loaded from mf.dll */
static const GUID MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE = {0xc60ac5fe, 0x252a, 0x478f, {0xa0, 0xef, 0xbc, 0x8f, 0xa5, 0xf7, 0xca, 0xd3}};
static const GUID MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID = {0x8ac3587a, 0x4ae7, 0x42d8, {0x99, 0xe0, 0x0a, 0x60, 0x13, 0xee, 0xf9, 0x0f}};
static const GUID MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME = {0x60d0e559, 0x52f8, 0x4fa2, {0xbb, 0xce, 0xac, 0xdb, 0x34, 0xa8, 0xec, 0x01}};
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
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

/* ------------------------------------------------------------------ constants */
#define MAX_IMG 640 /* largest model input side supported (buffers are sized for it) */
#define MAX_CLASSES 8
/* Two kinds of model are supported (detected from the ONNX output shape):
 *  - classifier  [1,N]        : N = 2 or 3 classes, order 0 = bird, 1 = drone, 2 = other (320x320, ImageNet norm)
 *  - YOLO detector [1,R,5+nc] : YOLOv5-style decoded output; the best "drone" box score is used (0..1 input, letterbox)
 * In both cases index 1 = drone in the verdict, and only drone raises the alarm. */
#define DRONE_IDX 1
static const char *CLASS_NAMES[3] = {"bird", "drone", "other"};
static int g_nclass = 2;  /* read from the model */
static int g_in = 320;    /* model input side in pixels, read from the model */
static int g_yolo = 0;    /* 1 = YOLO detector model */
static int g_conf_user = 0; /* 1 = --conf given on the command line */
static int g_yolo_rows = 0, g_yolo_cols = 0;
static float g_best_box[4]; /* last best drone box in model-input pixels (cx, cy, w, h), for the preview */
static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3] = {0.229f, 0.224f, 0.225f};

/* ------------------------------------------------------------------ config */
typedef struct {
    const char *model_path;   /* drone_yolov5s.onnx */
    const char *ort_lib;      /* path to onnxruntime.dll / libonnxruntime.so */
    const char *watch_dir;    /* folder mode: folder with incoming images (NULL = camera mode) */
    const char *led_file;     /* file to write '1'/'0' for the alarm LED (GPIO sysfs, LED class) */
    int led_invert;           /* 1 = active-low LED */
    const char *log_file;     /* optional log file */
    float conf;               /* minimum confidence to accept an answer */
    int confirm;              /* consecutive drone frames needed to raise the alarm (0 = auto) */
    int hold_s;               /* keep alarm this long after the last drone (blink mode) */
    int poll_ms;              /* folder polling interval */
    int max_seconds;          /* 0 = run forever (used for tests) */
    int camera_index;         /* camera number */
    int interval_ms;          /* pause between inferences */
    int stop_on_drone;        /* -1 auto (camera: yes, folder: no), 0 no, 1 yes */
    int alarm_s;              /* siren duration before the program closes */
    int tta;                  /* 1 = average original + mirrored image */
    int list_cams;            /* --list-cameras */
    const char *snap_dir;     /* where alarm snapshots are saved */
    const char *record_dir;   /* --record: save camera frames here instead of classifying */
    int record_ms;            /* --record-interval */
    int preview;              /* show the live window */
} Config;

static Config cfg = {"drone_yolov5s.onnx", NULL, NULL, NULL, 0, NULL, 0.80f, 0, 10, 500, 0,
                     0, 200, -1, 5, 1, 0, "alarms", NULL, 1000, 1};

static volatile int g_exit_code = 0;
static int g_save_frame = 0; /* --save-frame */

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
    long long alarm_until_ms; /* blink alarm is active while now < alarm_until_ms */
    long long last_loop_ms;   /* heartbeat of the inference thread */
    unsigned long processed;
    unsigned long drones;
    unsigned long birds;
    unsigned long uncertain;
    unsigned long failed;
    int fired;                /* drone confirmed: siren + close program */
    int t1_done;              /* inference thread finished */
    int cap_done;             /* capture thread finished (camera released) */
    unsigned long others;     /* 3-class model: frames classified "other" */
} Shared;
static Shared S = {PTHREAD_MUTEX_INITIALIZER, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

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
    char in_name[128], out_name[128];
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

    /* tensor names and input size come from the model, so different models work without changes */
    OrtAllocator *al = NULL;
    char *nm = NULL;
    if (!ORT_OK(g_ort->GetAllocatorWithDefaultOptions(&al), "GetAllocator")) return 0;
    if (!ORT_OK(g_ort->SessionGetInputName(m->sess, 0, al, &nm), "InputName")) return 0;
    snprintf(m->in_name, sizeof m->in_name, "%s", nm);
    al->Free(al, nm);
    if (!ORT_OK(g_ort->SessionGetOutputName(m->sess, 0, al, &nm), "OutputName")) return 0;
    snprintf(m->out_name, sizeof m->out_name, "%s", nm);
    al->Free(al, nm);

    OrtTypeInfo *ti = NULL;
    if (ORT_OK(g_ort->SessionGetInputTypeInfo(m->sess, 0, &ti), "InputTypeInfo")) {
        const OrtTensorTypeAndShapeInfo *tsi = NULL;
        size_t nd = 0;
        int64_t d[8] = {0};
        if (ORT_OK(g_ort->CastTypeInfoToTensorInfo(ti, &tsi), "CastTypeInfo") && tsi &&
            ORT_OK(g_ort->GetDimensionsCount(tsi, &nd), "GetDimensionsCount") && nd == 4 &&
            ORT_OK(g_ort->GetDimensions(tsi, d, 4), "GetDimensions") && d[2] == d[3] && d[2] >= 32 && d[2] <= MAX_IMG)
            g_in = (int)d[2];
        g_ort->ReleaseTypeInfo(ti);
    }
    return 1;
}

static void model_free(Model *m) {
    if (m->mem) g_ort->ReleaseMemoryInfo(m->mem);
    if (m->sess) g_ort->ReleaseSession(m->sess);
    if (m->env) g_ort->ReleaseEnv(m->env);
}

/* One forward pass: input NCHW float (1x3xSxS) -> logits[g_nclass]. The first call also learns the class count. */
static int model_run(Model *m, float *input, float *logits) {
    const char *in_names[1] = {m->in_name};
    const char *out_names[1] = {m->out_name};
    int64_t shape[4] = {1, 3, g_in, g_in};
    OrtValue *in = NULL, *out = NULL;
    int ok = 0;

    if (!ORT_OK(g_ort->CreateTensorWithDataAsOrtValue(m->mem, input, sizeof(float) * 3 * g_in * g_in, shape, 4,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in),
                "CreateTensor"))
        return 0;
    if (ORT_OK(g_ort->Run(m->sess, NULL, in_names, (const OrtValue *const *)&in, 1, out_names, 1, &out), "Run")) {
        float *p = NULL;
        OrtTensorTypeAndShapeInfo *info = NULL;
        size_t n = 0, nd = 0;
        int64_t d[8] = {0};
        if (ORT_OK(g_ort->GetTensorMutableData(out, (void **)&p), "GetTensorMutableData") &&
            ORT_OK(g_ort->GetTensorTypeAndShape(out, &info), "GetTensorTypeAndShape") &&
            ORT_OK(g_ort->GetTensorShapeElementCount(info, &n), "GetTensorShapeElementCount") &&
            ORT_OK(g_ort->GetDimensionsCount(info, &nd), "GetDimensionsCount") && nd <= 8 &&
            ORT_OK(g_ort->GetDimensions(info, d, nd), "GetDimensions")) {
            if (nd == 3 && d[2] >= 6 && d[1] > 0) {
                /* YOLO detector, decoded rows: cx, cy, w, h, objectness, class scores... Single class: drone.
                 * Several classes: the class named "drone" must be class 0 (true for single-class drone models). */
                g_yolo = 1;
                g_yolo_rows = (int)d[1];
                g_yolo_cols = (int)d[2];
                float best = 0;
                const float *r = p;
                logits[1] = logits[2] = logits[3] = logits[4] = 0;
                for (int i = 0; i < g_yolo_rows; i++, r += g_yolo_cols) {
                    float s = r[4] * r[5];
                    if (s > best) {
                        best = s;
                        logits[1] = r[0]; logits[2] = r[1]; logits[3] = r[2]; logits[4] = r[3];
                    }
                }
                logits[0] = best;
                g_nclass = 2;
                ok = 1;
            } else if (n >= 2 && n <= MAX_CLASSES) {
                for (size_t i = 0; i < n; i++) logits[i] = p[i];
                g_nclass = (int)n;
                ok = 1;
            } else {
                LOGE("unexpected model output size %d", (int)n);
            }
        }
        if (info) g_ort->ReleaseTensorTypeAndShapeInfo(info);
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

/* make a folder and all its parents ("data/other" etc.) */
static void mkdirs(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char c = *p;
            *p = 0;
            MKDIR(tmp);
            *p = c;
        }
    }
    MKDIR(tmp);
}

/* ------------------------------------------------------------------ image preprocessing */
/* RGB bytes (SxSx3, HWC) -> normalized float NCHW; flip = mirror horizontally (TTA like in training eval). */
static void to_tensor(const unsigned char *rgb, float *dst, int flip) {
    const int S = g_in, S2 = g_in * g_in;
    for (int y = 0; y < S; y++) {
        for (int x = 0; x < S; x++) {
            int sx = flip ? (S - 1 - x) : x;
            const unsigned char *px = rgb + (y * S + sx) * 3;
            for (int c = 0; c < 3; c++)
                dst[c * S2 + y * S + x] = g_yolo ? px[c] / 255.0f : (px[c] / 255.0f - MEAN[c]) / STD[c];
        }
    }
}

static void softmax_n(const float *l, int n, float *p) {
    float m = l[0], sum = 0;
    for (int i = 1; i < n; i++) if (l[i] > m) m = l[i];
    for (int i = 0; i < n; i++) { p[i] = expf(l[i] - m); sum += p[i]; }
    for (int i = 0; i < n; i++) p[i] /= sum;
}

typedef struct {
    float prob[MAX_CLASSES];
    int n;     /* number of classes */
    int label; /* class index, or -1 = uncertain */
    int best;  /* most likely class index */
} Verdict;

static const char *label_name(int label) {
    if (label < 0) return "uncertain";
    return label < 3 ? CLASS_NAMES[label] : "?";
}

/* RGB frame (w x h x 3) -> resize to SxS (bilinear, anti-aliased) -> model (+ flip-TTA) -> verdict. */
static int classify_rgb(Model *m, const unsigned char *rgb, int w, int h, float *buf_a, float *buf_b, Verdict *v) {
    const int S = g_in;
    unsigned char *rs = (unsigned char *)malloc((size_t)S * S * 3);
    if (!rs) return 0;
    int ok;
    if (g_yolo) {
        /* letterbox: keep the aspect ratio, pad with gray (114) like YOLO training */
        float r = (float)S / (float)(w > h ? w : h);
        int nw = (int)(w * r + 0.5f), nh = (int)(h * r + 0.5f);
        if (nw < 1) nw = 1;
        if (nh < 1) nh = 1;
        unsigned char *tmp = (unsigned char *)malloc((size_t)nw * nh * 3);
        if (!tmp) { free(rs); return 0; }
        ok = stbir_resize_uint8_generic(rgb, w, h, 0, tmp, nw, nh, 0, 3, STBIR_ALPHA_CHANNEL_NONE, 0, STBIR_EDGE_CLAMP,
                                        STBIR_FILTER_TRIANGLE, STBIR_COLORSPACE_LINEAR, NULL);
        memset(rs, 114, (size_t)S * S * 3);
        if (ok) {
            int ox = (S - nw) / 2, oy = (S - nh) / 2;
            for (int y = 0; y < nh; y++) memcpy(rs + ((size_t)(y + oy) * S + ox) * 3, tmp + (size_t)y * nw * 3, (size_t)nw * 3);
        }
        free(tmp);
    } else {
        ok = stbir_resize_uint8_generic(rgb, w, h, 0, rs, S, S, 0, 3, STBIR_ALPHA_CHANNEL_NONE, 0, STBIR_EDGE_CLAMP,
                                        STBIR_FILTER_TRIANGLE, STBIR_COLORSPACE_LINEAR, NULL);
    }
    if (!ok) {
        free(rs);
        LOGE("resize failed (%dx%d)", w, h);
        return 0;
    }

    float l1[MAX_CLASSES], l2[MAX_CLASSES], p1[MAX_CLASSES], p2[MAX_CLASSES];
    to_tensor(rs, buf_a, 0);
    if (cfg.tta && !g_yolo) to_tensor(rs, buf_b, 1);
    free(rs);
    if (!model_run(m, buf_a, l1)) return 0;
    if (g_yolo) {
        /* detector: P(drone) = best box score; no "bird" class, everything else is "no drone" */
        v->n = 2;
        v->prob[DRONE_IDX] = l1[0] > 1.0f ? 1.0f : l1[0];
        v->prob[0] = 1.0f - v->prob[DRONE_IDX];
        v->best = v->prob[DRONE_IDX] >= 0.5f ? DRONE_IDX : 0;
        v->label = v->prob[DRONE_IDX] >= cfg.conf ? DRONE_IDX : 0;
        memcpy(g_best_box, l1 + 1, sizeof g_best_box);
#ifdef TEST_FORCE_DRONE
        v->prob[DRONE_IDX] = 0.99f;
        v->label = v->best = DRONE_IDX;
#endif
        return 1;
    }
    int n = g_nclass;
    softmax_n(l1, n, p1);
    if (cfg.tta) {
        if (!model_run(m, buf_b, l2)) return 0;
        softmax_n(l2, n, p2);
    } else {
        memcpy(p2, p1, sizeof p1);
    }
    v->n = n;
    v->best = 0;
    for (int i = 0; i < n; i++) {
        v->prob[i] = 0.5f * (p1[i] + p2[i]);
        if (v->prob[i] > v->prob[v->best]) v->best = i;
    }
    v->label = v->prob[v->best] >= cfg.conf ? v->best : -1;
#ifdef TEST_FORCE_DRONE /* test build only: pretend every frame is a drone (to test the alarm path) */
    for (int i = 0; i < n; i++) v->prob[i] = 0.005f;
    v->prob[DRONE_IDX] = 0.99f;
    v->label = v->best = DRONE_IDX;
#endif
    return 1;
}

/* Load an image file and classify it. */
static int classify_file(Model *m, const char *path, float *buf_a, float *buf_b, Verdict *v) {
    int w, h, n;
    FILE *fp = fopen_u8(path, "rb");
    unsigned char *img = fp ? stbi_load_from_file(fp, &w, &h, &n, 3) : NULL;
    if (fp) fclose(fp);
    if (!img) {
        LOGE("cannot read image %s: %s", path, stbi_failure_reason());
        return 0;
    }
    int ok = classify_rgb(m, img, w, h, buf_a, buf_b, v);
    stbi_image_free(img);
    return ok;
}

/* ------------------------------------------------------------------ live preview data (shared with the window) */
typedef struct {
    pthread_mutex_t mu;
    unsigned char *bgrx; /* w*h*4, top-down */
    int w, h;
    char text[160];
    int state; /* 0 normal, 1 drone suspected, 2 uncertain/other info */
    unsigned long rec_count;
} Preview;
static Preview P = {PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0, "waiting for camera...", 0, 0};

static void preview_set_text(const char *text, int state) {
    pthread_mutex_lock(&P.mu);
    snprintf(P.text, sizeof P.text, "%s", text);
    P.state = state;
    pthread_mutex_unlock(&P.mu);
}

static void preview_publish(const unsigned char *rgb, int w, int h) {
    if (!cfg.preview) return;
    pthread_mutex_lock(&P.mu);
    if (!P.bgrx || P.w != w || P.h != h) {
        free(P.bgrx);
        P.bgrx = (unsigned char *)malloc((size_t)w * h * 4);
        P.w = w;
        P.h = h;
    }
    if (P.bgrx) {
        for (size_t i = 0, n = (size_t)w * h; i < n; i++) {
            P.bgrx[i * 4 + 0] = rgb[i * 3 + 2];
            P.bgrx[i * 4 + 1] = rgb[i * 3 + 1];
            P.bgrx[i * 4 + 2] = rgb[i * 3 + 0];
            P.bgrx[i * 4 + 3] = 0;
        }
    }
    pthread_mutex_unlock(&P.mu);
}

/* ------------------------------------------------------------------ camera (Windows: Media Foundation) */
#ifdef _WIN32
typedef HRESULT(WINAPI *PFN_CreateSourceReader)(IMFMediaSource *, IMFAttributes *, IMFSourceReader **);

typedef struct {
    IMFSourceReader *rd;
    IMFMediaSource *src;
    int w, h, stride, bottom_up;
    unsigned char *rgb; /* w*h*3, valid until the next cam_grab */
} Cam;

static int mf_init(void) {
    CoInitializeEx(NULL, COINIT_MULTITHREADED); /* S_FALSE / RPC_E_CHANGED_MODE are fine */
    return SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_FULL));
}

static int cam_enum(IMFActivate ***devs, UINT32 *n) {
    IMFAttributes *a = NULL;
    *devs = NULL;
    *n = 0;
    if (FAILED(MFCreateAttributes(&a, 1))) return 0;
    IMFAttributes_SetGUID(a, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    HMODULE mf = LoadLibraryA("mf.dll");
    PFN_MFEnumDeviceSources enumerate = mf ? (PFN_MFEnumDeviceSources)GetProcAddress(mf, "MFEnumDeviceSources") : NULL;
    HRESULT hr = enumerate ? enumerate(a, devs, n) : E_FAIL;
    IMFAttributes_Release(a);
    return SUCCEEDED(hr);
}

static void cam_name(IMFActivate *act, char *out, size_t n) {
    WCHAR *w = NULL;
    UINT32 len = 0;
    out[0] = 0;
    if (SUCCEEDED(IMFActivate_GetAllocatedString(act, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &w, &len)) && w) {
        WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)n, NULL, NULL);
        CoTaskMemFree(w);
    }
}

static int cam_list(void) {
    IMFActivate **devs;
    UINT32 n;
    if (!cam_enum(&devs, &n)) {
        LOGE("cannot enumerate cameras");
        return 0;
    }
    LOGI("%u camera(s) found", (unsigned)n);
    for (UINT32 i = 0; i < n; i++) {
        char name[256];
        cam_name(devs[i], name, sizeof name);
        LOGI("  camera %u: %s", (unsigned)i, name);
        IMFActivate_Release(devs[i]);
    }
    CoTaskMemFree(devs);
    return 1;
}

/* read frame size / stride of the current (converted) output type */
static void cam_query_type(Cam *c) {
    IMFMediaType *mt = NULL;
    UINT64 fs = 0;
    UINT32 st = 0;
    if (FAILED(IMFSourceReader_GetCurrentMediaType(c->rd, (DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mt))) return;
    if (SUCCEEDED(IMFMediaType_GetUINT64(mt, &MF_MT_FRAME_SIZE, &fs))) {
        c->w = (int)(fs >> 32);
        c->h = (int)(fs & 0xffffffffu);
    }
    if (SUCCEEDED(IMFMediaType_GetUINT32(mt, &MF_MT_DEFAULT_STRIDE, &st)) && (int)st != 0) {
        int s = (int)st;
        c->bottom_up = s < 0;
        c->stride = s < 0 ? -s : s;
    } else { /* RGB32 without stride info: bottom-up DIB layout */
        c->bottom_up = 1;
        c->stride = c->w * 4;
    }
    IMFMediaType_Release(mt);
    free(c->rgb);
    c->rgb = (unsigned char *)malloc((size_t)c->w * c->h * 3);
}

static void cam_close(Cam *c) {
    if (!c) return;
    if (c->rd) IMFSourceReader_Release(c->rd);
    if (c->src) {
        IMFMediaSource_Shutdown(c->src);
        IMFMediaSource_Release(c->src);
    }
    free(c->rgb);
    free(c);
}

static Cam *cam_open(int index) {
    IMFActivate **devs;
    UINT32 n;
    Cam *c = (Cam *)calloc(1, sizeof *c);
    if (!c) return NULL;
    if (!cam_enum(&devs, &n) || n == 0) {
        LOGE("no camera found");
        free(c);
        return NULL;
    }
    if (index < 0 || (UINT32)index >= n) {
        LOGE("camera %d does not exist (found %u); use --list-cameras", index, (unsigned)n);
    } else {
        char name[256];
        cam_name(devs[index], name, sizeof name);
        LOGI("opening camera %d: %s", index, name);
        if (FAILED(IMFActivate_ActivateObject(devs[index], &IID_IMFMediaSource, (void **)&c->src)))
            LOGE("cannot activate camera %d (is it used by another program?)", index);
    }
    for (UINT32 i = 0; i < n; i++) IMFActivate_Release(devs[i]);
    CoTaskMemFree(devs);
    if (!c->src) {
        cam_close(c);
        return NULL;
    }

    HMODULE mfrw = LoadLibraryA("mfreadwrite.dll");
    PFN_CreateSourceReader create = mfrw ? (PFN_CreateSourceReader)GetProcAddress(mfrw, "MFCreateSourceReaderFromMediaSource") : NULL;
    IMFAttributes *ra = NULL;
    IMFMediaType *mt = NULL;
    int ok = 0;
    if (!create) {
        LOGE("mfreadwrite.dll not available");
    } else if (SUCCEEDED(MFCreateAttributes(&ra, 1))) {
        IMFAttributes_SetUINT32(ra, &MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE); /* YUY2/NV12/MJPG -> RGB32 */
        if (FAILED(create(c->src, ra, &c->rd))) {
            LOGE("cannot create the camera reader");
        } else if (SUCCEEDED(MFCreateMediaType(&mt))) {
            IMFMediaType_SetGUID(mt, &MF_MT_MAJOR_TYPE, &MFMediaType_Video);
            IMFMediaType_SetGUID(mt, &MF_MT_SUBTYPE, &MFVideoFormat_RGB32);
            if (FAILED(IMFSourceReader_SetCurrentMediaType(c->rd, (DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, NULL, mt)))
                LOGE("camera does not deliver a format that can be converted to RGB");
            else
                ok = 1;
        }
    }
    if (mt) IMFMediaType_Release(mt);
    if (ra) IMFAttributes_Release(ra);
    if (!ok) {
        cam_close(c);
        return NULL;
    }
    cam_query_type(c);
    if (c->w <= 0 || c->h <= 0 || !c->rgb) {
        LOGE("camera reported an invalid frame size");
        cam_close(c);
        return NULL;
    }
    return c;
}

/* 1 = frame in c->rgb, 0 = no frame yet, -1 = error / end of stream */
static int cam_grab(Cam *c) {
    DWORD si = 0, flags = 0;
    LONGLONG ts = 0;
    IMFSample *s = NULL;
    HRESULT hr = IMFSourceReader_ReadSample(c->rd, (DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &si, &flags, &ts, &s);
    if (FAILED(hr)) return -1;
    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) {
        if (s) IMFSample_Release(s);
        return -1;
    }
    if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) cam_query_type(c);
    if (!s) return 0;

    int ok = 0;
    IMFMediaBuffer *b = NULL;
    if (SUCCEEDED(IMFSample_ConvertToContiguousBuffer(s, &b))) {
        BYTE *p = NULL;
        DWORD maxlen = 0, curlen = 0;
        if (SUCCEEDED(IMFMediaBuffer_Lock(b, &p, &maxlen, &curlen))) {
            if ((long long)curlen >= (long long)c->stride * c->h && c->stride >= c->w * 4) {
                for (int y = 0; y < c->h; y++) {
                    const unsigned char *row = p + (size_t)(c->bottom_up ? (c->h - 1 - y) : y) * c->stride;
                    unsigned char *dst = c->rgb + (size_t)y * c->w * 3;
                    for (int x = 0; x < c->w; x++) { /* memory order is B,G,R,X */
                        dst[x * 3 + 0] = row[x * 4 + 2];
                        dst[x * 3 + 1] = row[x * 4 + 1];
                        dst[x * 3 + 2] = row[x * 4 + 0];
                    }
                }
                ok = 1;
            }
            IMFMediaBuffer_Unlock(b);
        }
        IMFMediaBuffer_Release(b);
    }
    IMFSample_Release(s);
    return ok ? 1 : 0;
}
#else /* camera capture is implemented for Windows only (use --watch on other systems) */
typedef struct {
    int w, h;
    unsigned char *rgb;
} Cam;
static int mf_init(void) { return 1; }
static int cam_list(void) { LOGE("camera capture is only implemented on Windows; use --watch DIR"); return 0; }
static Cam *cam_open(int index) { (void)index; LOGE("camera capture is only implemented on Windows; use --watch DIR"); return NULL; }
static int cam_grab(Cam *c) { (void)c; return -1; }
static void cam_close(Cam *c) { (void)c; }
#endif

/* ------------------------------------------------------------------ alarm: LED / button and siren */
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

/* one 250 ms siren step (alternating two tones); blocks for ~250 ms */
static void siren_step(int phase) {
#ifdef _WIN32
    if (!Beep(phase ? 1500 : 900, 250)) SLEEP_MS(250); /* no sound device: just wait */
#else
    fputc('\a', stderr);
    fflush(stderr);
    SLEEP_MS(250);
    (void)phase;
#endif
}

static void save_snapshot(const unsigned char *rgb, int w, int h, float p_drone) {
    char path[512], ts[32];
    time_t t = time(NULL);
    mkdirs(cfg.snap_dir);
    strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", localtime(&t));
    snprintf(path, sizeof path, "%s/drone_%s_%d.jpg", cfg.snap_dir, ts, (int)(p_drone * 100));
    if (stbi_write_jpg(path, w, h, 3, rgb, 90)) LOGW("snapshot saved: %s", path);
    else LOGW("could not save snapshot %s", path);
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
    int streak;     /* consecutive drone verdicts */
    int last_label; /* previous verdict (camera mode logs only changes) */
} InferCtx;

/* "bird=3.1% drone=96.9% other=0.0%" */
static void probs_text(const Verdict *v, char *out, size_t n) {
    out[0] = 0;
    for (int i = 0; i < v->n && i < 3; i++) {
        size_t l = strlen(out);
        snprintf(out + l, n - l, "%s%s=%.1f%%", i ? " " : "", CLASS_NAMES[i], v->prob[i] * 100);
    }
}

/* Update counters / alarm state for one verdict. Returns 1 when the drone alarm was fired. */
static int apply_verdict(InferCtx *c, const char *src, const Verdict *v, const unsigned char *rgb, int w, int h,
                         long long dt_ms) {
    int cam_mode = cfg.watch_dir == NULL;
    int fired = 0;
    char probs[128];
    probs_text(v, probs, sizeof probs);
    const char *what = v->label == DRONE_IDX ? "DRONE" : label_name(v->label);

    if (!cam_mode || v->label == DRONE_IDX || v->label != c->last_label)
        LOGI("%s %s -> %s (%lld ms)", src, probs, what, dt_ms);
    c->last_label = v->label;

    pthread_mutex_lock(&S.mu);
    S.processed++;
    S.last_loop_ms = now_ms();
    if (v->label == DRONE_IDX) {
        S.drones++;
        c->streak++;
        if (c->streak >= cfg.confirm) {
            S.alarm_until_ms = now_ms() + (long long)cfg.hold_s * 1000;
            if (cfg.stop_on_drone) {
                S.fired = 1;
                fired = 1;
            }
        }
    } else {
        c->streak = 0;
        if (v->label == 0) S.birds++;
        else if (v->label == 2) S.others++;
        else S.uncertain++;
    }
    pthread_mutex_unlock(&S.mu);

    if (cam_mode) {
        char t[160];
        if (v->label == DRONE_IDX) snprintf(t, sizeof t, "DRONE? %.0f%%  (%d/%d)", v->prob[1] * 100, c->streak, cfg.confirm);
        else if (v->label < 0) snprintf(t, sizeof t, "uncertain (best: %s %.0f%%)", label_name(v->best), v->prob[v->best] * 100);
        else snprintf(t, sizeof t, "%s %.0f%%", label_name(v->label), v->prob[v->label] * 100);
        preview_set_text(t, v->label == DRONE_IDX ? 1 : (v->label < 0 ? 2 : 0));
    }

    if (v->label == DRONE_IDX) {
        LOGW("DRONE DETECTED %s confidence=%.1f%% (%d/%d)", src, v->prob[1] * 100, c->streak, cfg.confirm);
        if (fired && rgb) save_snapshot(rgb, w, h, v->prob[1]);
    }
    return fired;
}

static int process_one(InferCtx *c, const char *name) {
    char path[2048], src[1100];
    Verdict v;
    snprintf(path, sizeof path, "%s/%s", cfg.watch_dir, name);
    snprintf(src, sizeof src, "image=%s", name);

    long long t0 = now_ms();
    if (!classify_file(c->model, path, c->buf_a, c->buf_b, &v)) {
        pthread_mutex_lock(&S.mu);
        S.failed++;
        pthread_mutex_unlock(&S.mu);
        move_to(path, "failed", name);
        return 1;
    }
    apply_verdict(c, src, &v, NULL, 0, 0, now_ms() - t0);
    move_to(path, "processed", name);
    return 1;
}

static void folder_loop(InferCtx *c) {
    LOGI("[thread1] folder mode: watching '%s' (conf>=%.0f%%)", cfg.watch_dir, cfg.conf * 100);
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
        int fired = S.fired;
        pthread_mutex_unlock(&S.mu);
        if (fired) break;
        if (!did_work) SLEEP_MS(cfg.poll_ms);
    }
}

/* ---- newest camera frame, handed from the capture thread to the inference thread */
typedef struct {
    pthread_mutex_t mu;
    unsigned char *rgb;
    int w, h;
    unsigned long seq;
} Latest;
static Latest L = {PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0, 0};

static void *capture_thread(void *arg) {
    (void)arg;
    int errors = 0;
    unsigned long rec_n = 0;
    long long last_rec = 0;
    mf_init();
    Cam *cam = cam_open(cfg.camera_index);
    if (!cam) {
        LOGE("[capture] cannot start the camera, exiting");
        g_exit_code = 3;
        g_running = 0;
        pthread_mutex_lock(&S.mu);
        S.cap_done = 1;
        pthread_mutex_unlock(&S.mu);
        return NULL;
    }
    LOGI("[capture] camera %d opened: %dx%d", cfg.camera_index, cam->w, cam->h);
    if (cfg.record_dir) {
        mkdirs(cfg.record_dir);
        LOGI("[capture] RECORD mode: saving a frame every %d ms to %s (stop with Esc / Ctrl+C)", cfg.record_ms, cfg.record_dir);
    }
    while (g_running) {
        int r = cam_grab(cam);
        if (r < 0) {
            if (++errors >= 20) {
                LOGE("camera stopped delivering frames, exiting");
                g_exit_code = 4;
                g_running = 0;
                break;
            }
            SLEEP_MS(200);
            continue;
        }
        if (r == 0) {
            SLEEP_MS(5);
            continue;
        }
        errors = 0;
        preview_publish(cam->rgb, cam->w, cam->h);

        if (g_save_frame) { /* --save-frame: write the first frame so the camera view can be checked, then stop */
            char path[512];
            mkdirs(cfg.snap_dir);
            snprintf(path, sizeof path, "%s/camera_test.jpg", cfg.snap_dir);
            stbi_write_jpg(path, cam->w, cam->h, 3, cam->rgb, 90);
            LOGI("camera test frame saved: %s (%dx%d)", path, cam->w, cam->h);
            g_running = 0;
            break;
        }
        if (cfg.record_dir) {
            long long t = now_ms();
            if (t - last_rec >= cfg.record_ms) {
                char path[1024], ts[32], txt[64];
                time_t tt = time(NULL);
                last_rec = t;
                strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", localtime(&tt));
                snprintf(path, sizeof path, "%s/frame_%s_%03d.jpg", cfg.record_dir, ts, (int)(t % 1000));
                if (stbi_write_jpg(path, cam->w, cam->h, 3, cam->rgb, 92)) rec_n++;
                snprintf(txt, sizeof txt, "REC  %lu frames saved", rec_n);
                preview_set_text(txt, 3);
                if (rec_n % 20 == 0) LOGI("[capture] %lu frames saved", rec_n);
            }
        } else {
            pthread_mutex_lock(&L.mu);
            if (!L.rgb || L.w != cam->w || L.h != cam->h) {
                free(L.rgb);
                L.rgb = (unsigned char *)malloc((size_t)cam->w * cam->h * 3);
                L.w = cam->w;
                L.h = cam->h;
            }
            if (L.rgb) {
                memcpy(L.rgb, cam->rgb, (size_t)cam->w * cam->h * 3);
                L.seq++;
            }
            pthread_mutex_unlock(&L.mu);
        }
    }
    cam_close(cam);
    LOGI("[capture] camera released (%lu frames recorded)", rec_n);
    pthread_mutex_lock(&S.mu);
    S.cap_done = 1;
    pthread_mutex_unlock(&S.mu);
    return NULL;
}

static void camera_loop(InferCtx *c) {
    if (cfg.record_dir) { /* recording only: nothing to classify */
        while (g_running) SLEEP_MS(100);
        return;
    }
    LOGI("[thread1] camera mode: camera %d, conf>=%.0f%%, confirm=%d frames", cfg.camera_index, cfg.conf * 100, cfg.confirm);
    unsigned char *local = NULL;
    int lw = 0, lh = 0;
    unsigned long last_seq = 0;
    while (g_running) {
        int got = 0;
        pthread_mutex_lock(&L.mu);
        if (L.rgb && L.seq != last_seq) {
            if (!local || lw != L.w || lh != L.h) {
                free(local);
                local = (unsigned char *)malloc((size_t)L.w * L.h * 3);
                lw = L.w;
                lh = L.h;
            }
            if (local) {
                memcpy(local, L.rgb, (size_t)lw * lh * 3);
                last_seq = L.seq;
                got = 1;
            }
        }
        pthread_mutex_unlock(&L.mu);
        if (!got) {
            SLEEP_MS(10);
            continue;
        }

        Verdict v;
        long long t0 = now_ms();
        if (!classify_rgb(c->model, local, lw, lh, c->buf_a, c->buf_b, &v)) {
            pthread_mutex_lock(&S.mu);
            S.failed++;
            pthread_mutex_unlock(&S.mu);
            SLEEP_MS(200);
            continue;
        }
        if (apply_verdict(c, "camera", &v, local, lw, lh, now_ms() - t0)) break; /* drone confirmed */
        SLEEP_MS(cfg.interval_ms);
    }
    free(local);
}

static void *inference_thread(void *arg) {
    InferCtx *c = (InferCtx *)arg;
    if (cfg.watch_dir) folder_loop(c);
    else camera_loop(c);
    pthread_mutex_lock(&S.mu);
    S.t1_done = 1;
    pthread_mutex_unlock(&S.mu);
    LOGI("[thread1] inference stopped");
    return NULL;
}

/* ------------------------------------------------------------------ thread 2: supervisor (always running) */
static void *supervisor_thread(void *arg) {
    (void)arg;
    long long last_beat = now_ms(), fired_end = 0;
    int was_alarm = 0, stall_reported = 0, siren = 0, phase = 0;
    LOGI("[thread2] supervisor started");

    while (g_running) {
        long long t = now_ms();
        pthread_mutex_lock(&S.mu);
        long long until = S.alarm_until_ms, loop = S.last_loop_ms;
        unsigned long p = S.processed, dr = S.drones, bi = S.birds, un = S.uncertain, fa = S.failed, ot = S.others;
        int fired = S.fired;
        pthread_mutex_unlock(&S.mu);

        if (fired) { /* drone confirmed: siren + LED on, then close the program */
            if (!siren) {
                siren = 1;
                fired_end = t + (long long)cfg.alarm_s * 1000;
                LOGE("*** ALARM *** DRONE DETECTED - siren for %d s, then the program closes", cfg.alarm_s);
                led_set(1);
            }
            siren_step(phase ^= 1);
            if (now_ms() >= fired_end) {
                LOGE("alarm finished - closing the program (exit code 10)");
                g_exit_code = 10;
                g_running = 0;
            }
            continue;
        }

        int alarm = t < until;
        if (alarm && !was_alarm) LOGW("ALARM ON  - drone detected, LED blinking");
        if (!alarm && was_alarm) LOGI("ALARM OFF - no drone for %d s", cfg.hold_s);
        was_alarm = alarm;
        led_set(alarm ? (int)((t / 250) % 2 == 0) : 0); /* blink 2 Hz while alarmed */

        if (!cfg.record_dir) {
            if (loop && t - loop > 30000 && !stall_reported) {
                stall_reported = 1;
                LOGE("WATCHDOG: no frames / no response from the inference thread for 30 s");
            } else if (loop && t - loop <= 30000) {
                stall_reported = 0;
            }
        }

        if (t - last_beat >= 10000) {
            last_beat = t;
            LOGI("heartbeat: alive | processed=%lu drone=%lu %s=%lu other=%lu uncertain=%lu failed=%lu | alarm=%s", p,
                 dr, CLASS_NAMES[0], bi, ot, un, fa, alarm ? "ON" : "off");
        }
        SLEEP_MS(50);
    }
    if (!siren) led_set(0); /* after a drone alarm the LED stays ON (latched) */
    LOGI("[thread2] supervisor stopped");
    return NULL;
}

/* ------------------------------------------------------------------ live preview window (Windows, main thread) */
#ifdef _WIN32
static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_ERASEBKGND: return 1;
    case WM_TIMER: InvalidateRect(hwnd, NULL, FALSE); return 0;
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE || wp == 'Q') g_running = 0;
        return 0;
    case WM_CLOSE: g_running = 0; return 0;
    case WM_PAINT: {
        static HFONT font = NULL;
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        int cw = rc.right, ch = rc.bottom;
        if (cw > 0 && ch > 0) {
            HDC mem = CreateCompatibleDC(dc);
            HBITMAP bmp = CreateCompatibleBitmap(dc, cw, ch);
            HGDIOBJ old = SelectObject(mem, bmp);
            FillRect(mem, &rc, (HBRUSH)GetStockObject(BLACK_BRUSH));
            if (!font) font = CreateFontA(-26, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");

            char text[160];
            int state;
            pthread_mutex_lock(&P.mu);
            strncpy(text, P.text, sizeof text);
            text[sizeof text - 1] = 0;
            state = P.state;
            if (P.bgrx) {
                BITMAPINFO bi;
                memset(&bi, 0, sizeof bi);
                bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                bi.bmiHeader.biWidth = P.w;
                bi.bmiHeader.biHeight = -P.h; /* top-down */
                bi.bmiHeader.biPlanes = 1;
                bi.bmiHeader.biBitCount = 32;
                bi.bmiHeader.biCompression = BI_RGB;
                int dw = cw, dh = cw * P.h / P.w; /* keep the aspect ratio */
                if (dh > ch) { dh = ch; dw = ch * P.w / P.h; }
                SetStretchBltMode(mem, COLORONCOLOR);
                StretchDIBits(mem, (cw - dw) / 2, (ch - dh) / 2, dw, dh, 0, 0, P.w, P.h, P.bgrx, &bi, DIB_RGB_COLORS, SRCCOPY);
            }
            pthread_mutex_unlock(&P.mu);

            pthread_mutex_lock(&S.mu);
            int alarm = S.fired;
            pthread_mutex_unlock(&S.mu);

            RECT bar = {0, 0, cw, 44};
            COLORREF bg = alarm ? RGB(200, 0, 0) : (state == 1 ? RGB(200, 110, 0) : (state == 3 ? RGB(150, 0, 0) : (state == 2 ? RGB(80, 80, 80) : RGB(0, 110, 40))));
            HBRUSH br = CreateSolidBrush(bg);
            FillRect(mem, &bar, br);
            DeleteObject(br);
            SelectObject(mem, font);
            SetBkMode(mem, TRANSPARENT);
            SetTextColor(mem, RGB(255, 255, 255));
            const char *shown = alarm ? "*** ALARM - DRONE DETECTED ***" : text;
            TextOutA(mem, 12, 6, shown, (int)strlen(shown));

            BitBlt(dc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
            SelectObject(mem, old);
            DeleteObject(bmp);
            DeleteDC(mem);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

/* runs in the main thread until g_running becomes 0 */
static void preview_loop(long long start) {
    WNDCLASSA wc;
    memset(&wc, 0, sizeof wc);
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = GetModuleHandle(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = "DroneMonitorWnd";
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "Drone Monitor  -  Esc = quit", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                CW_USEDEFAULT, CW_USEDEFAULT, 840, 660, NULL, NULL, wc.hInstance, NULL);
    if (!hwnd) {
        LOGW("cannot create the preview window");
        while (g_running) SLEEP_MS(100);
        return;
    }
    SetTimer(hwnd, 1, 40, NULL);
    while (g_running) {
        MSG m;
        while (PeekMessage(&m, NULL, 0, 0, PM_REMOVE)) {
            TranslateMessage(&m);
            DispatchMessage(&m);
        }
        if (cfg.max_seconds > 0 && now_ms() - start >= (long long)cfg.max_seconds * 1000) g_running = 0;
        SLEEP_MS(10);
    }
    /* keep the window alive a moment so the ALARM banner is visible until the end */
    DestroyWindow(hwnd);
}
#endif

/* ------------------------------------------------------------------ main */
static void usage(const char *prog) {
    printf("usage: %s [options]\n"
           "  (no source option)   use the camera                    (camera 0), with a live preview window\n"
           "  --camera N         camera number                      (default 0)\n"
           "  --list-cameras     show the available cameras and exit\n"
           "  --no-preview       do not show the preview window\n"
           "  --record DIR       save camera frames to DIR (no detection) - to collect training images\n"
           "  --record-interval MS  time between saved frames       (default 1000)\n"
           "  --watch DIR        folder mode: classify images dropped into DIR instead of using a camera\n"
           "  --confirm N        drone frames in a row before the alarm (default 3 camera / 1 folder)\n"
           "  --alarm-seconds S  siren duration before the program closes (default 5)\n"
           "  --keep-running     do not close after a drone (blink the LED and continue)\n"
           "  --stop-on-drone    close after a drone also in folder mode\n"
           "  --interval MS      pause between inferences           (default 200)\n"
           "  --conf X           min confidence 0..1                (default 0.80)\n"
           "  --no-tta           do not use the mirrored-image average (2x faster, slightly less accurate)\n"
           "  --hold S           seconds the LED blinks in keep-running mode (default 10)\n"
           "  --snap-dir DIR     folder for alarm snapshots         (default alarms)\n"
           "  --save-frame       save one camera frame to <snap-dir>/camera_test.jpg and exit (check the view)\n"
           "  --model FILE       ONNX model                         (default drone_yolov5s.onnx)\n"
           "  --ort-lib FILE     onnxruntime library                (default: next to the program / system)\n"
           "  --led-file FILE    file to write 1/0 for the alarm LED, e.g. /sys/class/gpio/gpio17/value\n"
           "  --led-invert       LED is active-low\n"
           "  --log-file FILE    also write the log to this file\n"
           "  --max-seconds N    exit after N seconds (testing)\n"
           "exit codes: 0 normal, 10 drone alarm, 1 startup failed, 3 camera cannot start, 4 camera lost\n",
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
        else if (!strcmp(a, "--camera")) cfg.camera_index = atoi(NEXT);
        else if (!strcmp(a, "--list-cameras")) cfg.list_cams = 1;
        else if (!strcmp(a, "--no-preview")) cfg.preview = 0;
        else if (!strcmp(a, "--record")) cfg.record_dir = NEXT;
        else if (!strcmp(a, "--record-interval")) cfg.record_ms = atoi(NEXT);
        else if (!strcmp(a, "--interval")) cfg.interval_ms = atoi(NEXT);
        else if (!strcmp(a, "--alarm-seconds")) cfg.alarm_s = atoi(NEXT);
        else if (!strcmp(a, "--keep-running")) cfg.stop_on_drone = 0;
        else if (!strcmp(a, "--stop-on-drone")) cfg.stop_on_drone = 1;
        else if (!strcmp(a, "--no-tta")) cfg.tta = 0;
        else if (!strcmp(a, "--save-frame")) g_save_frame = 1;
        else if (!strcmp(a, "--snap-dir")) cfg.snap_dir = NEXT;
        else if (!strcmp(a, "--conf")) { cfg.conf = (float)atof(NEXT); g_conf_user = 1; }
        else if (!strcmp(a, "--confirm")) cfg.confirm = atoi(NEXT);
        else if (!strcmp(a, "--hold")) cfg.hold_s = atoi(NEXT);
        else if (!strcmp(a, "--led-file")) cfg.led_file = NEXT;
        else if (!strcmp(a, "--led-invert")) cfg.led_invert = 1;
        else if (!strcmp(a, "--log-file")) cfg.log_file = NEXT;
        else if (!strcmp(a, "--max-seconds")) cfg.max_seconds = atoi(NEXT);
        else { usage(argv[0]); return strcmp(a, "--help") ? 2 : 0; }
    }
    int cam_mode = cfg.watch_dir == NULL;
    if (cfg.confirm <= 0) cfg.confirm = cam_mode ? 3 : 1;
    if (cfg.stop_on_drone < 0) cfg.stop_on_drone = cam_mode ? 1 : 0;
    if (cfg.alarm_s < 1) cfg.alarm_s = 1;
    if (cfg.record_ms < 100) cfg.record_ms = 100;
    if (g_save_frame || !cam_mode) cfg.preview = 0;
#ifndef _WIN32
    cfg.preview = 0;
#endif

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

    if (cfg.list_cams) {
        mf_init();
        return cam_list() ? 0 : 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    int need_model = !(cam_mode && (cfg.record_dir || g_save_frame));
    LOGI("drone_monitor starting (model=%s source=%s conf=%.2f confirm=%d stop_on_drone=%d)", cfg.model_path,
         cam_mode ? "camera" : cfg.watch_dir, cfg.conf, cfg.confirm, cfg.stop_on_drone);
    if (!cam_mode) MKDIR(cfg.watch_dir);

    Model model;
    memset(&model, 0, sizeof model);
    if (need_model) {
        if (!load_ort_api(cfg.ort_lib) || !model_load(&model, cfg.model_path)) {
            LOGE("startup failed, exiting");
            return 1;
        }
        /* learn the class count with a dummy frame */
        float *probe = (float *)calloc((size_t)3 * g_in * g_in, sizeof(float)), lg[MAX_CLASSES];
        if (probe && model_run(&model, probe, lg)) {
            if (g_yolo) {
                CLASS_NAMES[0] = "no-drone";
                if (!g_conf_user) cfg.conf = 0.50f; /* detector scores are lower than classifier probabilities */
                LOGI("model loaded: %s (YOLO drone detector, input %dx%d, %d boxes, confidence >= %.2f)", cfg.model_path,
                     g_in, g_in, g_yolo_rows, cfg.conf);
            } else {
                LOGI("model loaded: %s (%d classes: %s, %s%s, input %dx%d)", cfg.model_path, g_nclass, CLASS_NAMES[0],
                     CLASS_NAMES[1], g_nclass > 2 ? ", other" : "", g_in, g_in);
            }
        } else {
            LOGI("model loaded: %s", cfg.model_path);
        }
        free(probe);
    }

    InferCtx ctx = {&model, (float *)malloc(sizeof(float) * 3 * g_in * g_in),
                    (float *)malloc(sizeof(float) * 3 * g_in * g_in), 0, -2};
    if (!ctx.buf_a || !ctx.buf_b) { LOGE("out of memory"); return 1; }
    S.last_loop_ms = now_ms();

    pthread_t t1, t2, t3;
    if (pthread_create(&t1, NULL, inference_thread, &ctx) != 0 || pthread_create(&t2, NULL, supervisor_thread, NULL) != 0) {
        LOGE("cannot create threads");
        return 1;
    }
    if (cam_mode) {
        if (pthread_create(&t3, NULL, capture_thread, NULL) != 0) {
            LOGE("cannot create the capture thread");
            return 1;
        }
    } else {
        S.cap_done = 1;
    }

    long long start = now_ms();
#ifdef _WIN32
    if (cfg.preview) preview_loop(start);
#endif
    while (g_running) {
        SLEEP_MS(100);
        if (cfg.max_seconds > 0 && now_ms() - start >= (long long)cfg.max_seconds * 1000) g_running = 0;
    }
    LOGI("shutting down...");

    /* the camera read can block if the camera stops sending frames: wait max 3 s, then give up on the threads */
    int t1_done = 0, cap_done = 0;
    for (int i = 0; i < 30 && !(t1_done && cap_done); i++) {
        pthread_mutex_lock(&S.mu);
        t1_done = S.t1_done;
        cap_done = S.cap_done;
        pthread_mutex_unlock(&S.mu);
        if (!(t1_done && cap_done)) SLEEP_MS(100);
    }
    if (t1_done) pthread_join(t1, NULL);
    else LOGW("inference thread did not finish; exiting anyway");
    if (cam_mode) {
        if (cap_done) pthread_join(t3, NULL);
        else LOGW("capture thread is blocked in the camera driver; exiting anyway");
    }
    pthread_join(t2, NULL);

    if (t1_done && cap_done) {
        if (need_model) model_free(&model);
        free(ctx.buf_a);
        free(ctx.buf_b);
    }
    LOGI("stopped. processed=%lu drone=%lu %s=%lu other=%lu uncertain=%lu failed=%lu exit_code=%d", S.processed,
         S.drones, CLASS_NAMES[0], S.birds, S.others, S.uncertain, S.failed, g_exit_code);
#ifndef _WIN32
    closelog();
#endif
    if (g_logfile) fclose(g_logfile);
    return g_exit_code;
}
