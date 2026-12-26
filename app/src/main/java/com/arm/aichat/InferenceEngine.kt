// From llama.cpp examples/llama.android/lib/src/main/java/com/arm/aichat/InferenceEngine.kt
// @TODO: Use code from submodule instead of hard copy

package com.arm.aichat

import com.arm.aichat.InferenceEngine.State
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

/**
 * Interface defining the core LLM inference operations.
 */
interface InferenceEngine {
    /**
     * Current state of the inference engine
     */
    val state: StateFlow<State>

    /**
     * Load a model from the given path.
     *
     * @throws UnsupportedArchitectureException if model architecture not supported
     */
    /**
     * @param contextSize n_ctx for the llama context. 0 (default) lets the native side pick
     *                    [DEFAULT_CONTEXT_SIZE].
     */
    suspend fun loadModel(pathToModel: String, contextSize: Int = 0)

    /**
     * Sends a system prompt to the loaded model
     */
    suspend fun setSystemPrompt(systemPrompt: String)

    /**
     * 开关模型的"思考"（chat template 的 enable_thinking）。
     * 建议在 loadModel 之后、sendUserPrompt 之前调用。
     */
    suspend fun setThinkingEnabled(enabled: Boolean)

    /**
     * CPU 线程数（0 = 自动）。下次 loadModel 生效。
     */
    suspend fun setThreads(threads: Int)

    /**
     * 采样参数：温度 / top_p / top_k / 重复惩罚。立即生效。
     */
    suspend fun setSamplerParams(temp: Float, topP: Float, topK: Int, penalty: Float)

    /** 立刻中断正在进行的生成 */
    fun cancelGeneration()

    /**
     * Sends a user prompt to the loaded model and returns a Flow of generated tokens.
     */
    fun sendUserPrompt(message: String, predictLength: Int = DEFAULT_PREDICT_LENGTH): Flow<String>

    /**
     * Runs a benchmark with the specified parameters.
     */
    suspend fun bench(pp: Int, tg: Int, pl: Int, nr: Int = 1): String

    /**
     * Unloads the currently loaded model.
     */
    fun cleanUp()

    /**
     * Cleans up resources when the engine is no longer needed.
     */
    fun destroy()

    /**
     * States of the inference engine
     */
    sealed class State {
        object Uninitialized : State()
        object Initializing : State()
        object Initialized : State()

        object LoadingModel : State()
        object UnloadingModel : State()
        object ModelReady : State()

        object Benchmarking : State()
        object ProcessingSystemPrompt : State()
        object ProcessingUserPrompt : State()

        object Generating : State()

        data class Error(val exception: Exception) : State()
    }

    companion object {
        const val DEFAULT_PREDICT_LENGTH = 1024
        const val DEFAULT_CONTEXT_SIZE = 8192
    }
}

val State.isUninterruptible
    get() = this is State.Initializing ||
        this is State.LoadingModel ||
        this is State.UnloadingModel ||
        this is State.Benchmarking ||
        this is State.ProcessingSystemPrompt ||
        this is State.ProcessingUserPrompt

val State.isModelLoaded: Boolean
    get() = this is State.ModelReady ||
        this is State.Benchmarking ||
        this is State.ProcessingSystemPrompt ||
        this is State.ProcessingUserPrompt ||
        this is State.Generating

class UnsupportedArchitectureException : Exception()