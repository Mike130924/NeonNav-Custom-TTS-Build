#include <jni.h>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>
#include "neutts.h"

namespace {
neutts_model *g_model = nullptr;
neutts_voice *g_voice = nullptr;
std::atomic<bool> g_cancelled{false};
std::mutex g_model_mutex;

struct StreamContext {
    JNIEnv *env;
    jobject callback;
    jmethodID audio_method;
    jmethodID word_method;
    bool failed = false;
};

int on_audio(const float *samples, size_t count, void *user) {
    auto *ctx = static_cast<StreamContext *>(user);
    if (g_cancelled.load() || ctx->failed) return 0;
    constexpr size_t CHUNK = 2048;
    for (size_t offset = 0; offset < count; offset += CHUNK) {
        if (g_cancelled.load()) return 0;
        const size_t n = std::min(CHUNK, count - offset);
        jshortArray audio = ctx->env->NewShortArray(static_cast<jsize>(n));
        if (!audio) { ctx->failed = true; return 0; }
        std::vector<jshort> pcm(n);
        for (size_t i = 0; i < n; ++i) {
            const float value = std::max(-1.0f, std::min(1.0f, samples[offset + i]));
            pcm[i] = static_cast<jshort>(static_cast<int>(value * 32767.0f));
        }
        ctx->env->SetShortArrayRegion(audio, 0, static_cast<jsize>(n), pcm.data());
        if (!ctx->env->ExceptionCheck())
            ctx->env->CallVoidMethod(ctx->callback, ctx->audio_method, audio);
        ctx->env->DeleteLocalRef(audio);
        if (ctx->env->ExceptionCheck()) { ctx->failed = true; return 0; }
    }
    return g_cancelled.load() ? 0 : 1;
}

void on_word(int index, const char *text, double start_s, double end_s, void *user) {
    auto *ctx = static_cast<StreamContext *>(user);
    if (g_cancelled.load() || ctx->failed || !text) return;
    jstring word = ctx->env->NewStringUTF(text);
    if (!word) { ctx->failed = true; return; }
    ctx->env->CallVoidMethod(ctx->callback, ctx->word_method,
        static_cast<jint>(index), word, static_cast<jdouble>(start_s),
        static_cast<jdouble>(end_s));
    ctx->env->DeleteLocalRef(word);
    if (ctx->env->ExceptionCheck()) ctx->failed = true;
}
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeOpenModel(
    JNIEnv *env, jclass, jstring backbone, jstring decoder, jstring data_dir, jint threads) {
    if (!backbone || !decoder) return NEUTTS_ERR_INVALID_ARG;
    const char *bp = env->GetStringUTFChars(backbone, nullptr);
    const char *dp = env->GetStringUTFChars(decoder, nullptr);
    const char *data = data_dir ? env->GetStringUTFChars(data_dir, nullptr) : nullptr;
    if (!bp || !dp || (data_dir && !data)) {
        if (bp) env->ReleaseStringUTFChars(backbone, bp);
        if (dp) env->ReleaseStringUTFChars(decoder, dp);
        if (data) env->ReleaseStringUTFChars(data_dir, data);
        return NEUTTS_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(g_model_mutex);
    if (g_voice) { neutts_voice_close(g_voice); g_voice = nullptr; }
    if (g_model) { neutts_model_close(g_model); g_model = nullptr; }
    neutts_options options = neutts_options_default();
    options.n_threads = threads;
    options.data_dir = data;
    options.neural_engine = NEUTTS_NEURAL_ENGINE_OFF;
    options.telemetry = 0;
    const neutts_status status = neutts_model_open(bp, dp, &options, &g_model);
    env->ReleaseStringUTFChars(backbone, bp);
    env->ReleaseStringUTFChars(decoder, dp);
    if (data) env->ReleaseStringUTFChars(data_dir, data);
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeOpenVoice(
    JNIEnv *env, jclass, jstring path, jstring transcript, jstring language) {
    if (!path || !transcript || !language) return NEUTTS_ERR_INVALID_ARG;
    const char *p = env->GetStringUTFChars(path, nullptr);
    const char *t = env->GetStringUTFChars(transcript, nullptr);
    const char *l = env->GetStringUTFChars(language, nullptr);
    if (!p || !t || !l) {
        if (p) env->ReleaseStringUTFChars(path, p);
        if (t) env->ReleaseStringUTFChars(transcript, t);
        if (l) env->ReleaseStringUTFChars(language, l);
        return NEUTTS_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(g_model_mutex);
    if (!g_model) {
        env->ReleaseStringUTFChars(path, p);
        env->ReleaseStringUTFChars(transcript, t);
        env->ReleaseStringUTFChars(language, l);
        return NEUTTS_ERR_INVALID_MODEL;
    }
    if (g_voice) { neutts_voice_close(g_voice); g_voice = nullptr; }
    const neutts_status status = neutts_voice_open(g_model, p, t, l, &g_voice);
    env->ReleaseStringUTFChars(path, p);
    env->ReleaseStringUTFChars(transcript, t);
    env->ReleaseStringUTFChars(language, l);
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeSynthesize(
    JNIEnv *env, jclass, jstring text, jstring language, jlong seed, jobject callback) {
    if (!text || !language || !callback) return NEUTTS_ERR_INVALID_ARG;
    const char *input = env->GetStringUTFChars(text, nullptr);
    const char *lang = env->GetStringUTFChars(language, nullptr);
    if (!input || !lang) {
        if (input) env->ReleaseStringUTFChars(text, input);
        if (lang) env->ReleaseStringUTFChars(language, lang);
        return NEUTTS_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(g_model_mutex);
    if (!g_model || !g_voice) {
        env->ReleaseStringUTFChars(text, input);
        env->ReleaseStringUTFChars(language, lang);
        return NEUTTS_ERR_INVALID_MODEL;
    }
    jclass cls = env->GetObjectClass(callback);
    jmethodID audio = cls ? env->GetMethodID(cls, "onAudio", "([S)V") : nullptr;
    jmethodID word = cls ? env->GetMethodID(cls, "onWord", "(ILjava/lang/String;DD)V") : nullptr;
    if (!audio || !word) {
        if (cls) env->DeleteLocalRef(cls);
        env->ReleaseStringUTFChars(text, input);
        env->ReleaseStringUTFChars(language, lang);
        return NEUTTS_ERR_INVALID_ARG;
    }
    g_cancelled.store(false);
    StreamContext context{env, callback, audio, word, false};
    neutts_status status = neutts_synthesize_stream_words(
        g_model, g_voice, input, lang, static_cast<uint64_t>(seed),
        on_audio, on_word, &context, nullptr);
    if (context.failed && env->ExceptionCheck()) {
        env->ExceptionClear();
        status = NEUTTS_ERR_INTERNAL;
    }
    env->DeleteLocalRef(cls);
    env->ReleaseStringUTFChars(text, input);
    env->ReleaseStringUTFChars(language, lang);
    return static_cast<jint>(status);
}

extern "C" JNIEXPORT void JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeStop(JNIEnv *, jclass) {
    g_cancelled.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_reecedunn_espeak_NeuttsEngine_nativeClose(JNIEnv *, jclass) {
    g_cancelled.store(true);
    std::lock_guard<std::mutex> lock(g_model_mutex);
    if (g_voice) { neutts_voice_close(g_voice); g_voice = nullptr; }
    if (g_model) { neutts_model_close(g_model); g_model = nullptr; }
}
