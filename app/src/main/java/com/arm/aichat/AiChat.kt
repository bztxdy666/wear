// From llama.cpp examples/llama.android/lib/src/main/java/com/arm/aichat/AiChat.kt
// @TODO: Use code from submodule instead of hard copy

package com.arm.aichat

import android.content.Context
import com.arm.aichat.internal.InferenceEngineImpl

/**
 * Main entry point for Arm's AI Chat library.
 */
object AiChat {
    /**
     * Get the inference engine single instance.
     */
    fun getInferenceEngine(context: Context) = InferenceEngineImpl.getInstance(context)
}