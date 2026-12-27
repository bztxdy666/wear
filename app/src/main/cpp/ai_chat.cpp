#include <android/log.h>
#include <jni.h>
#include <iomanip>
#include <cmath>
#include <string>
#include <unistd.h>
#include <sampling.h>

#include "logging.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

template<class T>
static std::string join(const std::vector<T> &values, const std::string &delim) {
    std::ostringstream str;
    for (size_t i = 0; i < values.size(); i++) {
        str << values[i];
        if (i < values.size() - 1) { str << delim; }
    }
    return str.str();
}

/**
 * LLama resources: context, model, batch and sampler
 */
constexpr int   N_THREADS_MIN           = 2;
constexpr int   N_THREADS_MAX           = 4;
constexpr int   N_THREADS_HEADROOM      = 2;

static int      g_n_threads_override   = 0; // 0 = 自动

constexpr int   DEFAULT_CONTEXT_SIZE    = 8192;
static int      g_ctx_size              = DEFAULT_CONTEXT_SIZE;
constexpr int   OVERFLOW_HEADROOM       = 4;
constexpr int   BATCH_SIZE              = 512;
constexpr float DEFAULT_SAMPLER_TEMP    = 0.3f;
constexpr float DEFAULT_TOP_P           = 0.95f;
constexpr int   DEFAULT_TOP_K           = 40;
constexpr float DEFAULT_REPEAT_PENALTY  = 1.0f;

static float    g_sampler_temp     = DEFAULT_SAMPLER_TEMP;
static float    g_sampler_top_p    = DEFAULT_TOP_P;
static int      g_sampler_top_k    = DEFAULT_TOP_K;
static float    g_sampler_penalty  = DEFAULT_REPEAT_PENALTY;

static llama_model                      * g_model;
static llama_context                    * g_context;
static common_batch                       g_batch;
static common_chat_templates_ptr          g_chat_templates;
static common_sampler                   * g_sampler;

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_init(JNIEnv *env, jobject /*unused*/, jstring nativeLibDir) {
    // Set llama log handler to Android
    llama_log_set(aichat_android_log_callback, nullptr);

    // Loading all CPU backend variants
    const auto *path_to_backend = env->GetStringUTFChars(nativeLibDir, 0);
    LOGi("Loading backends from %s", path_to_backend);
    ggml_backend_load_all_from_path(path_to_backend);
    env->ReleaseStringUTFChars(nativeLibDir, path_to_backend);

    // Initialize backends
    llama_backend_init();
    LOGi("Backend initiated; Log handler set.");
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_load(JNIEnv *env, jobject, jstring jmodel_path) {
    llama_model_params model_params = llama_model_default_params();

    const auto *model_path = env->GetStringUTFChars(jmodel_path, 0);
    LOGd("%s: Loading model from: \n%s\n", __func__, model_path);

    auto *model = llama_model_load_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(jmodel_path, model_path);
    if (!model) {
        return 1;
    }
    g_model = model;
    return 0;
}

static llama_context *init_context(llama_model *model, const int n_ctx = DEFAULT_CONTEXT_SIZE) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    // Multi-threading setup
    const int auto_threads = std::max(N_THREADS_MIN, std::min(N_THREADS_MAX,
                                                              (int) sysconf(_SC_NPROCESSORS_ONLN) -
                                                              N_THREADS_HEADROOM));
    const int n_threads = g_n_threads_override > 0 ? g_n_threads_override : auto_threads;
    LOGi("%s: Using %d threads (auto=%d, override=%d)", __func__, n_threads, auto_threads, g_n_threads_override);

    // Context parameters setup
    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    if (n_ctx > trained_context_size) {
        LOGw("%s: Model was trained with only %d context size! Enforcing %d context size...",
             __func__, trained_context_size, n_ctx);
    }
    ctx_params.n_ctx = n_ctx;
    g_ctx_size = n_ctx;
    ctx_params.n_batch = BATCH_SIZE;
    ctx_params.n_ubatch = BATCH_SIZE;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    auto *context = llama_init_from_model(g_model, ctx_params);
    if (context == nullptr) {
        LOGe("%s: llama_init_from_model() returned null)", __func__);
    }
    return context;
}

static common_sampler *new_sampler(float temp) {
    common_params_sampling sparams;
    sparams.temp = temp > 0.0f ? temp : g_sampler_temp;
    sparams.top_p = g_sampler_top_p;
    sparams.top_k = g_sampler_top_k;
    sparams.penalty_repeat = g_sampler_penalty;
    sparams.penalty_last_n = g_sampler_penalty > 1.0f ? 64 : 0;
    return common_sampler_init(g_model, sparams);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_prepare(JNIEnv * /*env*/, jobject /*unused*/, jint n_ctx_requested) {
    const int requested_ctx = n_ctx_requested > 0 ? (int) n_ctx_requested : DEFAULT_CONTEXT_SIZE;
    auto *context = init_context(g_model, requested_ctx);
    if (!context) { return 1; }
    g_context = context;
    g_batch = common_batch(context);
    g_chat_templates = common_chat_templates_init(g_model, "");
    g_sampler = new_sampler(g_sampler_temp);
    return 0;
}

static std::string get_backend() {
    std::vector<std::string> backends;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto *reg = ggml_backend_reg_get(i);
        std::string name = ggml_backend_reg_name(reg);
        if (name != "CPU") {
            backends.push_back(ggml_backend_reg_name(reg));
        }
    }
    return backends.empty() ? "CPU" : join(backends, ",");
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_systemInfo(JNIEnv *env, jobject /*unused*/) {
    return env->NewStringUTF(llama_print_system_info());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_benchModel(JNIEnv *env, jobject /*unused*/, jint pp, jint tg,
                                                      jint pl, jint nr) {
    auto *context = init_context(g_model, pp);
    if (!context) {
        const auto *const err_msg = "Fail to init_context! Bench aborted.";
        LOGe(err_msg);
        return env->NewStringUTF(err_msg);
    }

    auto pp_avg = 0.0;
    auto tg_avg = 0.0;
    auto pp_std = 0.0;
    auto tg_std = 0.0;

    const uint32_t n_ctx = llama_n_ctx(context);
    LOGi("n_ctx = %d", n_ctx);

    int i, j;
    int nri;
    for (nri = 0; nri < nr; nri++) {
        LOGi("Benchmark prompt processing (pp = %d)", pp);

        common_batch batch(context);

        const int n_tokens = pp;
        for (i = 0; i < n_tokens; i++) {
            batch.add(0, i, 0, false);
        }

        batch.set_output(batch.size() - 1, true);
        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp_start = ggml_time_us();
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOGe("llama_decode() failed during prompt processing");
        }
        const auto t_pp_end = ggml_time_us();

        // bench text generation

        LOGi("Benchmark text generation (tg = %d)", tg);

        llama_memory_clear(llama_get_memory(context), false);
        const auto t_tg_start = ggml_time_us();
        for (i = 0; i < tg; i++) {
            batch.clear();
            for (j = 0; j < pl; j++) {
                batch.add(0, i, j, true);
            }

            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOGe("llama_decode() failed during text generation");
            }
        }
        const auto t_tg_end = ggml_time_us();

        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp = double(t_pp_end - t_pp_start) / 1000000.0;
        const auto t_tg = double(t_tg_end - t_tg_start) / 1000000.0;

        const auto speed_pp = double(pp) / t_pp;
        const auto speed_tg = double(pl * tg) / t_tg;

        pp_avg += speed_pp;
        tg_avg += speed_tg;

        pp_std += speed_pp * speed_pp;
        tg_std += speed_tg * speed_tg;

        LOGi("pp %f t/s, tg %f t/s", speed_pp, speed_tg);
    }

    llama_free(context);

    pp_avg /= double(nr);
    tg_avg /= double(nr);

    if (nr > 1) {
        pp_std = sqrt(pp_std / double(nr - 1) - pp_avg * pp_avg * double(nr) / double(nr - 1));
        tg_std = sqrt(tg_std / double(nr - 1) - tg_avg * tg_avg * double(nr) / double(nr - 1));
    } else {
        pp_std = 0;
        tg_std = 0;
    }

    char model_desc[128];
    llama_model_desc(g_model, model_desc, sizeof(model_desc));

    const auto model_size = double(llama_model_size(g_model)) / 1024.0 / 1024.0 / 1024.0;
    const auto model_n_params = double(llama_model_n_params(g_model)) / 1e9;

    const auto backend = get_backend();
    std::stringstream result;
    result << std::setprecision(3);
    result << "| model | size | params | backend | test | t/s |\n";
    result << "| --- | --- | --- | --- | --- | --- |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | pp " << pp << " | " << pp_avg << " ± " << pp_std << " |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | tg " << tg << " | " << tg_avg << " ± " << tg_std << " |\n";
    return env->NewStringUTF(result.str().c_str());
}


/**
 * Completion loop's long-term states:
 * - chat management
 * - position tracking
 */
constexpr const char *ROLE_SYSTEM       = "system";
constexpr const char *ROLE_USER         = "user";
constexpr const char *ROLE_ASSISTANT    = "assistant";

static std::vector<common_chat_msg> chat_msgs;
static llama_pos system_prompt_position;
static llama_pos current_position;
static bool        g_enable_thinking = true;

static void reset_long_term_states(const bool clear_kv_cache = true) {
    chat_msgs.clear();
    system_prompt_position = 0;
    current_position = 0;

    if (clear_kv_cache)
        llama_memory_clear(llama_get_memory(g_context), false);
}

/**
 * TODO-hyin: implement sliding-window version as a better alternative
 *
 * Context shifting by discarding the older half of the tokens appended after system prompt:
 * - take the [system_prompt_position] first tokens from the original prompt
 * - take half of the last (system_prompt_position - system_prompt_position) tokens
 * - recompute the logits in batches
 */
static void shift_context() {
    const int n_discard = (current_position - system_prompt_position) / 2;
    LOGi("%s: Discarding %d tokens", __func__, n_discard);
    llama_memory_seq_rm(llama_get_memory(g_context), 0, system_prompt_position, system_prompt_position + n_discard);
    llama_memory_seq_add(llama_get_memory(g_context), 0, system_prompt_position + n_discard, current_position, -n_discard);
    current_position -= n_discard;
    LOGi("%s: Context shifting done! Current position: %d", __func__, current_position);
}

static std::string chat_add_and_format(const std::string &role, const std::string &content) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;

    // 用模型自带的 jinja 模板（Qwen3 等需要它才能正确套 thinking / 工具格式）
    common_chat_templates_inputs inputs;
    inputs.messages = chat_msgs;
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = (role == ROLE_USER);
    inputs.use_jinja = true;
    inputs.enable_thinking = g_enable_thinking;

    const auto params = common_chat_templates_apply(g_chat_templates.get(), inputs);
    chat_msgs.push_back(new_msg);
    const std::string full = params.prompt.str();
    LOGi("%s: Formatted %s message (%zu chars)", __func__, role.c_str(), full.size());
    return full;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_nativeSetThinking(JNIEnv * /*env*/, jobject /*unused*/,
                                                                  jboolean enabled) {
    g_enable_thinking = enabled;
    LOGi("%s: enable_thinking = %s", __func__, enabled ? "true" : "false");
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_nativeSetThreads(JNIEnv * /*env*/, jobject /*unused*/,
                                                                 jint n_threads) {
    // 0 = 自动；否则 clamp 到 1..16，下一次 prepare() 生效
    g_n_threads_override = n_threads <= 0 ? 0 : std::min(std::max(n_threads, 1), 16);
    LOGi("%s: n_threads override = %d", __func__, g_n_threads_override);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_nativeSetSamplerParams(
        JNIEnv * /*env*/, jobject /*unused*/,
        jfloat temp, jfloat top_p, jint top_k, jfloat penalty) {
    g_sampler_temp    = temp > 0.0f ? temp : DEFAULT_SAMPLER_TEMP;
    g_sampler_top_p   = (top_p > 0.0f && top_p <= 1.0f) ? top_p : DEFAULT_TOP_P;
    g_sampler_top_k   = top_k >= 0 ? (int) top_k : DEFAULT_TOP_K;
    g_sampler_penalty = penalty >= 1.0f ? penalty : 1.0f;
    LOGi("%s: temp=%.2f top_p=%.2f top_k=%d penalty=%.2f",
         __func__, g_sampler_temp, g_sampler_top_p, g_sampler_top_k, g_sampler_penalty);
    // 模型没加载时只保存参数，下次 load 时生效；避免对已释放的 sampler 二次释放
    if (g_sampler != nullptr && g_model != nullptr) {
        common_sampler_free(g_sampler);
        g_sampler = new_sampler(g_sampler_temp);
    }
}

/**
 * Completion loop's short-term states:
 * - stop generation position
 * - token chars caching
 * - current assistant message being generated
 */
static llama_pos stop_generation_position;
static std::string cached_token_chars;
static std::ostringstream assistant_ss;

static void reset_short_term_states() {
    stop_generation_position = 0;
    cached_token_chars.clear();
    assistant_ss.str("");
}

static int decode_tokens_in_batches(
        llama_context *context,
        common_batch &batch,
        const llama_tokens &tokens,
        const llama_pos start_pos,
        const bool compute_last_logit = false) {
    // Process tokens in batches using the global batch
    LOGd("%s: Decode %d tokens starting at position %d", __func__, (int) tokens.size(), start_pos);
    for (int i = 0; i < (int) tokens.size(); i += BATCH_SIZE) {
        const int cur_batch_size = std::min((int) tokens.size() - i, BATCH_SIZE);
        batch.clear();
        LOGv("%s: Preparing a batch size of %d starting at: %d", __func__, cur_batch_size, i);

        // Shift context if current batch cannot fit into the context
        if (start_pos + i + cur_batch_size >= g_ctx_size - OVERFLOW_HEADROOM) {
            LOGw("%s: Current batch won't fit into context! Shifting...", __func__);
            shift_context();
        }

        // Add tokens to the batch with proper positions
        for (int j = 0; j < cur_batch_size; j++) {
            const llama_token token_id = tokens[i + j];
            const llama_pos position = start_pos + i + j;
            const bool want_logit = compute_last_logit && (i + j == tokens.size() - 1);
            batch.add(token_id, position, 0, want_logit);
        }

        // Decode this batch
        const int decode_result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (decode_result) {
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
    }
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processSystemPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jsystem_prompt
) {
    if (g_context == nullptr || g_model == nullptr) {
        LOGe("%s: model not loaded", __func__);
        return 1;
    }
    // Reset long-term & short-term states
    reset_long_term_states();
    reset_short_term_states();

    // Obtain system prompt from JEnv
    const auto *system_prompt = env->GetStringUTFChars(jsystem_prompt, nullptr);
    LOGd("%s: System prompt received: \n%s", __func__, system_prompt);
    std::string formatted_system_prompt(system_prompt);

    // Format system prompt if applicable
    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_system_prompt = chat_add_and_format(ROLE_SYSTEM, system_prompt);
    }
    env->ReleaseStringUTFChars(jsystem_prompt, system_prompt);

    // Tokenize system prompt
    const auto system_tokens = common_tokenize(g_context, formatted_system_prompt,
                                               has_chat_template, has_chat_template);
    for (auto id: system_tokens) {
        LOGv("token: `%s`\t -> `%d`", common_token_to_piece(g_context, id).c_str(), id);
    }

    // Handle context overflow
    const int max_batch_size = g_ctx_size - OVERFLOW_HEADROOM;
    if ((int) system_tokens.size() > max_batch_size) {
        LOGe("%s: System prompt too long for context! %d tokens, max: %d",
             __func__, (int) system_tokens.size(), max_batch_size);
        return 1;
    }

    // Decode system tokens in batches
    if (decode_tokens_in_batches(g_context, g_batch, system_tokens, current_position)) {
        LOGe("%s: llama_decode() failed!", __func__);
        return 2;
    }

    // Update position
    system_prompt_position = current_position = (int) system_tokens.size();
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processUserPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring juser_prompt,
        jint n_predict
) {
    if (g_context == nullptr || g_model == nullptr) {
        LOGe("%s: model not loaded", __func__);
        return 1;
    }
    // Reset short-term states
    reset_short_term_states();

    // 每轮从零重建 KV：prompt 由模板整段重算（thinking 模式下 prefix 会变）
    llama_memory_clear(llama_get_memory(g_context), true);
    current_position = 0;
    system_prompt_position = 0;

    // Obtain and tokenize user prompt
    const auto *const user_prompt = env->GetStringUTFChars(juser_prompt, nullptr);
    LOGd("%s: User prompt received: \n%s", __func__, user_prompt);
    std::string formatted_user_prompt(user_prompt);

    // Format user prompt if applicable
    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_user_prompt = chat_add_and_format(ROLE_USER, user_prompt);
    }
    env->ReleaseStringUTFChars(juser_prompt, user_prompt);

    // Decode formatted user prompts
    auto user_tokens = common_tokenize(g_context, formatted_user_prompt, has_chat_template, has_chat_template);
    for (auto id: user_tokens) {
        LOGv("token: `%s`\t -> `%d`", common_token_to_piece(g_context, id).c_str(), id);
    }

    // Ensure user prompt doesn't exceed the context size by truncating if necessary.
    const int user_prompt_size = (int) user_tokens.size();
    const int max_batch_size = g_ctx_size - OVERFLOW_HEADROOM;
    if (user_prompt_size > max_batch_size) {
        const int skipped_tokens = user_prompt_size - max_batch_size;
        user_tokens.resize(max_batch_size);
        LOGw("%s: User prompt too long! Skipped %d tokens!", __func__, skipped_tokens);
    }

    // Decode user tokens in batches
    if (decode_tokens_in_batches(g_context, g_batch, user_tokens, current_position, true)) {
        LOGe("%s: llama_decode() failed!", __func__);
        return 2;
    }

    // Update position
    current_position += user_prompt_size;
    stop_generation_position = current_position + n_predict;
    return 0;
}

static bool is_valid_utf8(const char *string) {
    if (!string) { return true; }

    const auto *bytes = (const unsigned char *) string;
    int num;

    while (*bytes != 0x00) {
        if ((*bytes & 0x80) == 0x00) {
            // U+0000 to U+007F
            num = 1;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // U+0080 to U+07FF
            num = 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // U+0800 to U+FFFF
            num = 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // U+10000 to U+10FFFF
            num = 4;
        } else {
            return false;
        }

        bytes += 1;
        for (int i = 1; i < num; ++i) {
            if ((*bytes & 0xC0) != 0x80) {
                return false;
            }
            bytes += 1;
        }
    }
    return true;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_generateNextToken(
        JNIEnv *env,
        jobject /*unused*/
) {
    if (g_context == nullptr || g_sampler == nullptr || g_model == nullptr) {
        LOGe("%s: model not loaded", __func__);
        return nullptr;
    }
    // Infinite text generation via context shifting
    if (current_position >= g_ctx_size - OVERFLOW_HEADROOM) {
        LOGw("%s: Context full! Shifting...", __func__);
        shift_context();
    }

    // Stop if reaching the marked position
    if (current_position >= stop_generation_position) {
        LOGw("%s: STOP: hitting stop position: %d", __func__, stop_generation_position);
        return nullptr;
    }

    // Sample next token
    const auto new_token_id = common_sampler_sample(g_sampler, g_context, -1);
    common_sampler_accept(g_sampler, new_token_id, true);

    // Populate the batch with new token, then decode
    g_batch.clear();
    g_batch.add(new_token_id, current_position, 0, true);
    if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
        LOGe("%s: llama_decode() failed for generated token", __func__);
        return nullptr;
    }

    // Update position
    current_position++;

    // Stop if next token is EOG
    if (llama_vocab_is_eog(llama_model_get_vocab(g_model), new_token_id)) {
        LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
        chat_add_and_format(ROLE_ASSISTANT, assistant_ss.str());
        return nullptr;
    }

    // If not EOG, convert to text
    auto new_token_chars = common_token_to_piece(g_context, new_token_id);
    cached_token_chars += new_token_chars;

    // Create and return a valid UTF-8 Java string
    jstring result = nullptr;
    if (is_valid_utf8(cached_token_chars.c_str())) {
        result = env->NewStringUTF(cached_token_chars.c_str());
        LOGv("id: %d,\tcached: `%s`,\tnew: `%s`", new_token_id, cached_token_chars.c_str(), new_token_chars.c_str());

        assistant_ss << cached_token_chars;
        cached_token_chars.clear();
    } else {
        LOGv("id: %d,\tappend to cache", new_token_id);
        result = env->NewStringUTF("");
    }
    return result;
}


extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {
    // Reset long-term & short-term states
    reset_long_term_states();
    reset_short_term_states();

    // Free up resources（全部判空并置空，避免卸载后误用悬空指针二次释放）
    if (g_sampler != nullptr) {
        common_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    g_chat_templates.reset();
    g_batch = common_batch();
    if (g_context != nullptr) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_shutdown(JNIEnv *, jobject /*unused*/) {
    llama_backend_free();
}

/**
 * ---------------------------------------------------------------------------
 * Embedding（本地知识库 RAG 用）
 *
 * 与会话模型完全独立的一套 llama_model / llama_context，默认配套
 * bge-small-zh-v1.5-q8_0.gguf（约 25MB，512 维，CLS pooling）。
 * 调用顺序：embedLoad(path) -> embedText(text) -> ... -> embedFree()
 * ---------------------------------------------------------------------------
 */
static llama_model   * g_embed_model = nullptr;
static llama_context * g_embed_ctx   = nullptr;

static int embed_threads() {
    const int auto_threads = std::max(N_THREADS_MIN, std::min(N_THREADS_MAX,
                                                              (int) sysconf(_SC_NPROCESSORS_ONLN) - N_THREADS_HEADROOM));
    return g_n_threads_override > 0 ? g_n_threads_override : auto_threads;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_embedLoad(JNIEnv *env, jobject /*unused*/, jstring jmodel_path) {
    if (g_embed_ctx != nullptr) { llama_free(g_embed_ctx); g_embed_ctx = nullptr; }
    if (g_embed_model != nullptr) { llama_model_free(g_embed_model); g_embed_model = nullptr; }

    const auto *model_path = env->GetStringUTFChars(jmodel_path, nullptr);
    llama_model_params model_params = llama_model_default_params();
    auto *model = llama_model_load_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(jmodel_path, model_path);
    if (model == nullptr) {
        LOGe("%s: failed to load embedding model", __func__);
        return -1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    // 每块最多 CHUNK_CHARS=240 字（中文约 1 字 1 token）+ [CLS]/[SEP]，384 足够覆盖；
    // 比 512 小一截，attention/计算缓冲也小一截，2GB 手表更省内存
    ctx_params.n_ctx           = 384;
    ctx_params.n_batch         = 384;
    ctx_params.n_ubatch        = 384;
    ctx_params.n_threads       = embed_threads();
    ctx_params.n_threads_batch = embed_threads();
    ctx_params.embeddings      = true;
    // pooling_type 保持 UNSPECIFIED，由 GGUF 元数据决定（bge = CLS）

    auto *ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        LOGe("%s: failed to create embedding context", __func__);
        llama_model_free(model);
        return -1;
    }

    g_embed_model = model;
    g_embed_ctx   = ctx;
    const int dim = llama_model_n_embd_out(model);
    LOGi("%s: embedding model loaded, dim=%d, pooling=%d", __func__, dim, (int) llama_pooling_type(ctx));
    return dim;
}

extern "C"
JNIEXPORT jfloatArray JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_embedText(JNIEnv *env, jobject /*unused*/, jstring jtext) {
    if (g_embed_ctx == nullptr) { return nullptr; }

    const auto *text = env->GetStringUTFChars(jtext, nullptr);
    std::string input(text != nullptr ? text : "");
    if (text != nullptr) { env->ReleaseStringUTFChars(jtext, text); }
    if (input.empty()) { return nullptr; }

    // add_special=true：bge 会自动补 [CLS] / [SEP]
    auto tokens = common_tokenize(g_embed_ctx, input, true, false);
    if (tokens.empty()) { return nullptr; }

    // 截断超长输入并补回 [SEP]
    const int max_tokens = (int) llama_n_ctx(g_embed_ctx) - 2;
    if ((int) tokens.size() > max_tokens) {
        tokens.resize(max_tokens);
        tokens.push_back(llama_vocab_sep(llama_model_get_vocab(g_embed_model)));
    }

    llama_memory_clear(llama_get_memory(g_embed_ctx), true);
    common_batch batch(g_embed_ctx);
    for (int i = 0; i < (int) tokens.size(); i++) {
        batch.add(tokens[i], i, 0, true);
    }
    if (llama_process(g_embed_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) < 0) {
        LOGe("%s: llama_process failed", __func__);
        return nullptr;
    }

    const float *embd = nullptr;
    if (llama_pooling_type(g_embed_ctx) == LLAMA_POOLING_TYPE_NONE) {
        embd = llama_get_embeddings_ith(g_embed_ctx, -1);
    } else {
        embd = llama_get_embeddings_seq(g_embed_ctx, 0);
    }
    if (embd == nullptr) {
        LOGe("%s: null embedding", __func__);
        return nullptr;
    }

    // L2 归一化，之后余弦相似度 = 点积
    const int dim = llama_model_n_embd_out(g_embed_model);
    std::vector<float> out(dim);
    double norm = 0.0;
    for (int i = 0; i < dim; i++) {
        out[i] = embd[i];
        norm += (double) embd[i] * (double) embd[i];
    }
    norm = std::sqrt(norm);
    if (norm > 1e-8) {
        const float inv = (float) (1.0 / norm);
        for (int i = 0; i < dim; i++) { out[i] *= inv; }
    }

    jfloatArray result = env->NewFloatArray(dim);
    if (result != nullptr) {
        env->SetFloatArrayRegion(result, 0, dim, out.data());
    }
    return result;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_embedFree(JNIEnv * /*unused*/, jobject /*unused*/) {
    if (g_embed_ctx != nullptr) { llama_free(g_embed_ctx); g_embed_ctx = nullptr; }
    if (g_embed_model != nullptr) { llama_model_free(g_embed_model); g_embed_model = nullptr; }
    LOGi("%s: embedding model freed", __func__);
}
