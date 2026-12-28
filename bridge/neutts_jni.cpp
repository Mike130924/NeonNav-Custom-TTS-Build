#include <jni.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "neutts.h"

namespace {
neutts_model *g_model = nullptr;
std::unordered_map<std::string, neutts_voice *> g_voices;
std::mutex g_engine_mutex;
std::atomic<uint64_t> g_stop_generation{0};
std::atomic<uint64_t> g_cancelled_request{0};
std::atomic<uint64_t> g_active_request{0};

void append_utf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

bool from_java(JNIEnv *env, jstring value, std::string &out) {
    if (!value) return false;
    const jchar *chars = env->GetStringChars(value, nullptr);
    if (!chars) return false;
    const jsize length = env->GetStringLength(value);
    out.clear();
    out.reserve(static_cast<size_t>(length) * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < length) {
            const uint32_t low = chars[i + 1];
            if (low >= 0xdc00 && low <= 0xdfff) {
                cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                ++i;
            }
        }
        append_utf8(out, cp);
    }
    env->ReleaseStringChars(value, chars);
    return true;
}

jstring to_java(JNIEnv *env, const char *value) {
    if (!value) return nullptr;
    std::vector<jchar> chars;
    const auto *p = reinterpret_cast<const unsigned char *>(value);
    while (*p) {
        uint32_t cp;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xe0) == 0xc0 && p[1]) {
            cp = ((*p & 0x1f) << 6) | (p[1] & 0x3f); p += 2;
        } else if ((*p & 0xf0) == 0xe0 && p[1] && p[2]) {
            cp = ((*p & 0x0f) << 12) | ((p[1] & 0x3f) << 6) | (p[2] & 0x3f); p += 3;
        } else if ((*p & 0xf8) == 0xf0 && p[1] && p[2] && p[3]) {
            cp = ((*p & 7) << 18) | ((p[1] & 0x3f) << 12) |
                 ((p[2] & 0x3f) << 6) | (p[3] & 0x3f); p += 4;
        } else { cp = 0xfffd; ++p; }
        if (cp <= 0xffff) chars.push_back(static_cast<jchar>(cp));
        else {
            cp -= 0x10000;
            chars.push_back(static_cast<jchar>(0xd800 + (cp >> 10)));
            chars.push_back(static_cast<jchar>(0xdc00 + (cp & 0x3ff)));
        }
    }
    return env->NewString(chars.data(), static_cast<jsize>(chars.size()));
}

bool cancelled(uint64_t request_id, uint64_t stop_generation) {
    return g_stop_generation.load() != stop_generation ||
           (request_id != 0 && g_cancelled_request.load() == request_id);
}

struct StreamContext {
    JNIEnv *env;
    jobject callback;
    jmethodID audio_method;
    jmethodID word_method;
    uint64_t request_id;
    uint64_t stop_generation;
    bool failed = false;
};

int on_audio(const float *samples, size_t count, void *user) {
    auto *ctx = static_cast<StreamContext *>(user);
    if (cancelled(ctx->request_id, ctx->stop_generation) || ctx->failed) return 0;
    constexpr size_t chunk_size = 2048;
    for (size_t offset = 0; offset < count; offset += chunk_size) {
        if (cancelled(ctx->request_id, ctx->stop_generation)) return 0;
        const size_t n = std::min(chunk_size, count - offset);
        jshortArray audio = ctx->env->NewShortArray(static_cast<jsize>(n));
        if (!audio) { ctx->failed = true; return 0; }
        std::vector<jshort> pcm(n);
        for (size_t i = 0; i < n; ++i) {
            const float v = std::max(-1.0f, std::min(1.0f, samples[offset + i]));
            pcm[i] = static_cast<jshort>(static_cast<int>(v * 32767.0f));
        }
        ctx->env->SetShortArrayRegion(audio, 0, static_cast<jsize>(n), pcm.data());
        if (!ctx->env->ExceptionCheck())
            ctx->env->CallVoidMethod(ctx->callback, ctx->audio_method, audio);
        ctx->env->DeleteLocalRef(audio);
        if (ctx->env->ExceptionCheck()) { ctx->failed = true; return 0; }
    }
    return cancelled(ctx->request_id, ctx->stop_generation) ? 0 : 1;
}

void on_word(int index, const char *text, double start_s, double end_s, void *user) {
    auto *ctx = static_cast<StreamContext *>(user);
    if (cancelled(ctx->request_id, ctx->stop_generation) || ctx->failed || !text) return;
    jstring word = to_java(ctx->env, text);
    if (!word) { ctx->failed = true; return; }
    ctx->env->CallVoidMethod(ctx->callback, ctx->word_method,
        static_cast<jint>(index), word, static_cast<jdouble>(start_s),
        static_cast<jdouble>(end_s));
    ctx->env->DeleteLocalRef(word);
    if (ctx->env->ExceptionCheck()) ctx->failed = true;
}

void close_voices() {
    for (auto &entry : g_voices) neutts_voice_close(entry.second);
    g_voices.clear();
}
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeOpenModel(
    JNIEnv *env, jclass, jstring backbone, jstring decoder, jstring data_dir, jint threads) {
    std::string bp, dp, data;
    if (!from_java(env, backbone, bp) || !from_java(env, decoder, dp) ||
        (data_dir && !from_java(env, data_dir, data))) return NEUTTS_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    close_voices();
    if (g_model) { neutts_model_close(g_model); g_model = nullptr; }
    neutts_options options = neutts_options_default();
    options.n_threads = threads > 0 ? threads : 1;
    options.data_dir = data_dir ? data.c_str() : nullptr;
    options.neural_engine = NEUTTS_NEURAL_ENGINE_OFF;
    options.telemetry = 0;
    return static_cast<jint>(neutts_model_open(bp.c_str(), dp.c_str(), &options, &g_model));
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeOpenVoiceProfile(
    JNIEnv *env, jclass, jstring profile_id, jstring path, jstring transcript, jstring language,
    jintArray warnings) {
    std::string id, p, t, l;
    if (!from_java(env, profile_id, id) || id.empty() || !from_java(env, path, p) ||
        !from_java(env, transcript, t) || !from_java(env, language, l))
        return NEUTTS_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (!g_model) return NEUTTS_ERR_INVALID_MODEL;
    neutts_voice *voice = nullptr;
    uint32_t warning_bits = 0;
    neutts_status status = neutts_voice_open_ex(g_model, p.c_str(), t.c_str(), l.c_str(),
                                                 &voice, &warning_bits);
    if (status == NEUTTS_OK && voice) {
        auto it = g_voices.find(id);
        if (it != g_voices.end()) neutts_voice_close(it->second);
        g_voices[id] = voice;
    }
    if (warnings && env->GetArrayLength(warnings) > 0) {
        jint value = static_cast<jint>(warning_bits);
        env->SetIntArrayRegion(warnings, 0, 1, &value);
    }
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeCreateVoiceProfile(
    JNIEnv *env, jclass, jstring profile_id, jstring encoder_path, jshortArray pcm16,
    jint sample_rate, jstring transcript, jstring language, jstring output_path,
    jintArray warnings) {
    std::string id, encoder, text, lang, output;
    if (!from_java(env, profile_id, id) || id.empty() ||
        !from_java(env, encoder_path, encoder) || !from_java(env, transcript, text) ||
        !from_java(env, language, lang) || !from_java(env, output_path, output) || !pcm16)
        return NEUTTS_ERR_INVALID_ARG;
    const jsize length = env->GetArrayLength(pcm16);
    if (length <= 0 || sample_rate < 8000 || sample_rate > 192000)
        return NEUTTS_ERR_INVALID_ARG;
    std::vector<jshort> source(static_cast<size_t>(length));
    env->GetShortArrayRegion(pcm16, 0, length, source.data());
    if (env->ExceptionCheck()) return NEUTTS_ERR_INVALID_ARG;
    std::vector<float> samples(source.size());
    for (size_t i = 0; i < source.size(); ++i)
        samples[i] = static_cast<float>(source[i]) / 32768.0f;
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (!g_model) return NEUTTS_ERR_INVALID_MODEL;
    uint32_t warning_bits = 0;
    neutts_status status = neutts_voice_create_ex(g_model, encoder.c_str(), samples.data(),
        samples.size(), sample_rate, text.c_str(), lang.c_str(), output.c_str(), &warning_bits);
    if (warnings && env->GetArrayLength(warnings) > 0) {
        jint value = static_cast<jint>(warning_bits);
        env->SetIntArrayRegion(warnings, 0, 1, &value);
    }
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeCloseVoiceProfile(
    JNIEnv *env, jclass, jstring profile_id) {
    std::string id;
    if (!from_java(env, profile_id, id) || id.empty()) return NEUTTS_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    auto it = g_voices.find(id);
    if (it == g_voices.end()) return NEUTTS_ERR_NOT_FOUND;
    neutts_voice_close(it->second);
    g_voices.erase(it);
    return NEUTTS_OK;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeSynthesizeWithProfile(
    JNIEnv *env, jclass, jstring profile_id, jstring text, jstring language,
    jlong seed, jlong request_id, jobject callback) {
    std::string id, input, lang;
    if (!from_java(env, profile_id, id) || id.empty() ||
        !from_java(env, text, input) || !from_java(env, language, lang) || !callback)
        return NEUTTS_ERR_INVALID_ARG;
    jclass cls = env->GetObjectClass(callback);
    if (!cls) return NEUTTS_ERR_INVALID_ARG;
    jmethodID audio = env->GetMethodID(cls, "onAudio", "([S)V");
    jmethodID word = env->GetMethodID(cls, "onWord", "(ILjava/lang/String;DD)V");
    if (!audio || !word) { env->DeleteLocalRef(cls); return NEUTTS_ERR_INVALID_ARG; }

    std::lock_guard<std::mutex> lock(g_engine_mutex);
    auto it = g_voices.find(id);
    if (!g_model || it == g_voices.end()) {
        env->DeleteLocalRef(cls);
        return g_model ? NEUTTS_ERR_INVALID_VOICE : NEUTTS_ERR_INVALID_MODEL;
    }
    const uint64_t request = static_cast<uint64_t>(request_id);
    g_cancelled_request.store(0);
    g_active_request.store(request);
    StreamContext context{env, callback, audio, word, request, g_stop_generation.load(), false};
    neutts_status status = neutts_synthesize_stream_words(g_model, it->second,
        input.c_str(), lang.c_str(), static_cast<uint64_t>(seed),
        on_audio, on_word, &context, nullptr);
    if (context.failed && status == NEUTTS_OK) status = NEUTTS_ERR_INTERNAL;
    g_active_request.store(0);
    g_cancelled_request.store(0);
    env->DeleteLocalRef(cls);
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT void JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeStopRequest(JNIEnv *, jclass, jlong request_id) {
    if (request_id != 0 && g_active_request.load() == static_cast<uint64_t>(request_id))
        g_cancelled_request.store(static_cast<uint64_t>(request_id));
}

extern "C" JNIEXPORT void JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeStop(JNIEnv *, jclass) {
    g_stop_generation.fetch_add(1);
}

extern "C" JNIEXPORT void JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeClose(JNIEnv *, jclass) {
    g_stop_generation.fetch_add(1);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    close_voices();
    if (g_model) { neutts_model_close(g_model); g_model = nullptr; }
}
