package com.gemmeh.wearllama.presentation

import android.content.Intent
import android.os.Bundle
import android.os.PowerManager
import android.widget.Toast
import android.speech.RecognizerIntent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.lifecycleScope
import androidx.wear.compose.foundation.lazy.TransformingLazyColumn
import androidx.wear.compose.foundation.lazy.items
import androidx.wear.compose.foundation.lazy.rememberTransformingLazyColumnState
import androidx.wear.compose.material3.AppScaffold
import androidx.wear.compose.material3.Button
import androidx.wear.compose.material3.CircularProgressIndicator
import androidx.wear.compose.material3.ListHeader
import androidx.wear.compose.material3.ScreenScaffold
import androidx.wear.compose.material3.Text
import androidx.wear.compose.material3.TimeText
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import com.arm.aichat.UnsupportedArchitectureException
import com.gemmeh.wearllama.presentation.theme.WearLlamaTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale

class MainActivity : ComponentActivity() {
    private val modelLoadViewModel: ModelLoadViewModel by viewModels()

    private val messages = mutableStateListOf<ChatMessage>()
    private val loading = mutableStateOf(false)
    private val loadingText = mutableStateOf("")
    private val errorText = mutableStateOf<String?>(null)
    private val inputText = mutableStateOf("")
    private val perfText = mutableStateOf("")
    private val maxTurns = mutableStateOf(6)
    private val isGenerating = mutableStateOf(false)
    private val pickerMessage = mutableStateOf<String?>(null)
    private val screen = mutableStateOf<ScreenState>(ScreenState.Picker)
    private val contextSize = mutableStateOf(InferenceEngine.DEFAULT_CONTEXT_SIZE)
    private val thinkingEnabled = mutableStateOf(true)
    private val threads = mutableStateOf(0)
    private val predictLength = mutableStateOf(1024)
    private val temperature = mutableStateOf(0.7f)
    private val topP = mutableStateOf(0.95f)
    private val repeatPenalty = mutableStateOf(1.0f)
    private val systemPrompt = mutableStateOf("")

    // 本地知识库（RAG）
    private val kb by lazy { KnowledgeBase(applicationContext) }
    private val kbEnabled = mutableStateOf(false)
    private val kbBusy = mutableStateOf(false)
    private val kbStatus = mutableStateOf("")
    private val kbFiles = mutableStateOf(0)
    private val kbChunks = mutableStateOf(0)
    private val webSearchEnabled = mutableStateOf(false)
    private val searchProvider = mutableStateOf(WebSearch.PROVIDER_BING)
    private val searchApiKey = mutableStateOf("")
    private val searchApiUrl = mutableStateOf("")
    private val webSearch by lazy { WebSearch() }

    private lateinit var engine: InferenceEngine
    private var currentModelId: String? = null
    private var currentModelPath: String? = null
    private var generationJob: Job? = null
    private var modelLoadJob: Job? = null
    private var cleanupJob: Job? = null
    /** 所有会切换引擎状态的操作（卸载 / 加载 / 重置）都串行执行，避免并发把状态机搞乱 */
    private val engineMutex = Mutex()

    private lateinit var wakeLock: PowerManager.WakeLock

    private val speechLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val spoken = result.data
                ?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                ?.firstOrNull()
                ?.trim()
                .orEmpty()
            if (spoken.isNotEmpty()) inputText.value = spoken
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pm = getSystemService(POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WearLlama:InferenceWakeLock")

        contextSize.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getInt(KEY_CONTEXT_SIZE, InferenceEngine.DEFAULT_CONTEXT_SIZE)
        thinkingEnabled.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getBoolean(KEY_THINKING, true)
        threads.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getInt(KEY_THREADS, 0)
        predictLength.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getInt(KEY_PREDICT, 1024)
        temperature.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getFloat(KEY_TEMP, 0.7f)
        topP.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getFloat(KEY_TOP_P, 0.95f)
        repeatPenalty.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getFloat(KEY_PENALTY, 1.0f)
        systemPrompt.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getString(KEY_SYSTEM_PROMPT, "") ?: ""
        maxTurns.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getInt(KEY_MAX_TURNS, 6)
        kbEnabled.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getBoolean(KEY_KB_ENABLED, false)
        webSearchEnabled.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getBoolean(KEY_WEB_SEARCH, false)
        searchProvider.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getString(KEY_SEARCH_PROVIDER, WebSearch.PROVIDER_BING) ?: WebSearch.PROVIDER_BING
        searchApiKey.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getString(KEY_SEARCH_API_KEY, "") ?: ""
        searchApiUrl.value = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getString(KEY_SEARCH_API_URL, "") ?: ""
        refreshKnowledgeStatus()

        setContent {
            val modelUi by modelLoadViewModel.uiState.collectAsState()
            BackHandler(enabled = screen.value != ScreenState.Picker) {
                if (screen.value == ScreenState.Chat) {
                    stopGeneration()
                    // 离开聊天页后异步卸载模型释放内存；与“点模型加载”共用 engineMutex 串行执行，
                    // 避免两边并发抢 llamaDispatcher 把引擎状态卡在中间态，表现就是返回后点不动
                    cleanupJob?.cancel()
                    cleanupJob = lifecycleScope.launch(Dispatchers.IO) {
                        engineMutex.withLock {
                            try {
                                prepareEngineForReload()
                            } catch (_: Throwable) {
                            }
                        }
                    }
                }
                screen.value = ScreenState.Picker
            }
            WearLlamaTheme {
                when (screen.value) {
                    ScreenState.Picker -> ModelPickerScreen(
                        models = modelUi.models,
                        modelStates = modelUi.modelStates,
                        activeDownloadModelId = modelUi.activeDownloadModelId,
                        pickerMessage = pickerMessage.value,
                        onModelTap = { modelId -> onModelSelected(modelId) },
                        onImportTap = { requestStorageAndScan() },
                        contextSize = contextSize.value,
                        onContextSizeTap = { cycleContextSize() },
                        threads = threads.value,
                        onThreadsTap = { cycleThreads() },
                        temperature = temperature.value,
                        onTemperatureTap = { cycleTemperature() },
                        topP = topP.value,
                        onTopPTap = { cycleTopP() },
                        repeatPenalty = repeatPenalty.value,
                        onRepeatPenaltyTap = { cycleRepeatPenalty() },
                        systemPrompt = systemPrompt.value,
                        onSystemPromptChange = { updateSystemPrompt(it) },
                        kbEnabled = kbEnabled.value,
                        onKbToggle = { toggleKnowledgeBase() },
                        kbBusy = kbBusy.value,
                        kbStatus = kbStatus.value,
                        onKbRebuild = { rebuildKnowledgeBase() },
                        onKbRefresh = { refreshKnowledgeStatus() },
                        webSearchEnabled = webSearchEnabled.value,
                        onWebSearchToggle = { toggleWebSearch() },
                        searchProvider = searchProvider.value,
                        searchApiKey = searchApiKey.value,
                        searchApiUrl = searchApiUrl.value,
                        onSearchConfigChange = { provider, key, url ->
                            updateSearchConfig(provider, key, url)
                        },
                    )

                    ScreenState.Chat -> WearChatScreen(
                        messages = messages,
                        loading = loading.value,
                        loadingText = loadingText.value,
                        errorText = errorText.value,
                        isGenerating = isGenerating.value,
                        onMicTap = { launchSpeechRecognizer() },
                        onResetTap = { resetConversation() },
                        thinkingEnabled = thinkingEnabled.value,
                        onThinkingTap = { toggleThinking() },
                        predictLength = predictLength.value,
                        onPredictTap = { cyclePredictLength() },
                        perfText = perfText.value,
                        maxTurns = maxTurns.value,
                        onMaxTurnsTap = { cycleMaxTurns() },
                        inputText = inputText.value,
                        onInputChange = { inputText.value = it },
                        onStopTap = { stopGeneration() },
                        onSendTap = {
                            val text = inputText.value.trim()
                            if (text.isNotEmpty()) {
                                inputText.value = ""
                                sendUserPrompt(text)
                            }
                        },
                    )
                }
            }
        }
    }

    private fun onModelSelected(modelId: String) {
        if (modelLoadViewModel.isDownloadInProgress()) return
        if (kbBusy.value) {
            pickerMessage.value = "知识库正在处理中，请稍候再切换模型"
            return
        }
        pickerMessage.value = null
        modelLoadViewModel.clearModelError(modelId)
        modelLoadJob?.cancel()

        modelLoadJob = lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (!::engine.isInitialized) {
                    engine = AiChat.getInferenceEngine(applicationContext)
                    waitUntilInitialized(engine)
                }
                // 等返回聊天页时触发的后台卸载收尾，避免和本次加载并发
                cleanupJob?.join()

                val modelPath = modelLoadViewModel.prepareModel(modelId)

                engineMutex.withLock {
                    // 上一次的模型可能还停在 ModelReady / Generating：先收尾卸载回 Initialized，再加载新模型
                    prepareEngineForReload()

                    withContext(Dispatchers.Main) {
                        loading.value = true
                        loadingText.value = "正在加载模型…"
                        errorText.value = null
                        screen.value = ScreenState.Chat
                    }

                    engine.setThreads(threads.value)
                    engine.loadModel(modelPath, contextSize.value)
                    engine.setSamplerParams(
                        temperature.value,
                        topP.value,
                        40,
                        repeatPenalty.value,
                    )
                    engine.setThinkingEnabled(thinkingEnabled.value)
                    systemPrompt.value.takeIf { it.isNotBlank() }?.let {
                        engine.setSystemPrompt(it)
                    }
                    currentModelId = modelId
                    currentModelPath = modelPath
                }

                withContext(Dispatchers.Main) {
                    loading.value = false
                    loadingText.value = ""
                    errorText.value = null
                    messages.clear()
                    isGenerating.value = false
                    pickerMessage.value = null
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    val unsupported = t is UnsupportedArchitectureException
                    val currentState = modelLoadViewModel.uiState.value.modelStates[modelId]
                    if (currentState !is ModelUiState.Error) {
                        modelLoadViewModel.markLoadError(
                            modelId,
                            if (unsupported) "Model not supported" else (t.message ?: "Load failed"),
                        )
                        pickerMessage.value = if (unsupported) {
                            "该模型不支持（架构不支持）"
                        } else {
                            "加载失败：${t.message ?: t::class.java.simpleName}"
                        }
                    }
                    loading.value = false
                    loadingText.value = ""
                    errorText.value = t.message
                    screen.value = ScreenState.Picker
                }
            }
        }
    }

    private suspend fun waitUntilInitialized(engine: InferenceEngine) {
        val state = engine.state.first {
            it is InferenceEngine.State.Initialized || it is InferenceEngine.State.Error
        }
        if (state is InferenceEngine.State.Error) throw state.exception
        while (engine.state.value !is InferenceEngine.State.Initialized) delay(20)
    }

    /** 等引擎落到可清理 / 可重新加载的稳定状态（ModelReady / Error / Initialized） */
    private suspend fun awaitEngineSettled(): InferenceEngine.State =
        engine.state.first {
            it is InferenceEngine.State.ModelReady ||
                it is InferenceEngine.State.Error ||
                it is InferenceEngine.State.Initialized
        }

    /**
     * 在 loadModel 之前把引擎收尾到 Initialized（调用方需持有 engineMutex）：
     *  - 若还有生成在跑：cancelGeneration() 后等它停下
     *  - 若旧模型还加载着（ModelReady）或处于 Error：cleanUp() 卸载 / 复位
     *  - 任何一步超时都会抛异常而不是静默返回，避免停在中间态导致之后“点不动”
     */
    private suspend fun prepareEngineForReload() {
        if (!::engine.isInitialized) return
        try {
            engine.cancelGeneration()
        } catch (_: Throwable) {
        }
        val settled = withTimeoutOrNull(15_000L) { awaitEngineSettled() }
            ?: throw IllegalStateException("引擎复位超时：${engine.state.value.javaClass.simpleName}")
        if (settled is InferenceEngine.State.ModelReady || settled is InferenceEngine.State.Error) {
            try {
                engine.cleanUp()
            } catch (_: Throwable) {
            }
        }
        withTimeoutOrNull(20_000L) {
            engine.state.first { it is InferenceEngine.State.Initialized }
        } ?: throw IllegalStateException("引擎卸载超时：${engine.state.value.javaClass.simpleName}")
    }

    private fun launchSpeechRecognizer() {
        if (loading.value || isGenerating.value) return
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault())
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Speak now")
        }
        speechLauncher.launch(intent)
    }

    private fun requestStorageAndScan() {
        if (modelLoadViewModel.isDownloadInProgress()) return
        modelLoadViewModel.refreshAllStates()
        pickerMessage.value = "正在扫描 /sdcard/WearLlama …"
    }

    private fun sendUserPrompt(userText: String) {
        generationJob?.cancel()
        // 先裁剪，再追加，避免 assistantIndex 错位
        trimHistory(extra = 2)
        messages.add(ChatMessage(userText, isUser = true))
        val assistantIndex = messages.size
        messages.add(ChatMessage("", isUser = false))
        isGenerating.value = true
        errorText.value = null
        perfText.value = ""

        generationJob = lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (!wakeLock.isHeld) wakeLock.acquire(30 * 60 * 1000L)
                engine.setThinkingEnabled(thinkingEnabled.value)

                // 知识库检索（RAG）：命中则把资料拼进本次提问里
                var promptForModel = userText
                var ragNote = ""
                var kbHit = false
                if (kbEnabled.value) {
                    try {
                        val embedFile = kb.embeddingModelFile()
                        if (embedFile.exists() && kb.readMeta() != null) {
                            val dim = engine.loadEmbedModel(embedFile.absolutePath)
                            if (dim > 0) {
                                val hits = kb.search(userText, embed = { text -> engine.embed(text) })
                                if (hits.isNotEmpty()) {
                                    promptForModel = kb.buildPrompt(userText, hits)
                                    val sources = hits.map { it.chunk.source }.distinct().joinToString("、")
                                    ragNote = "📚 %d 段（%s）· ".format(hits.size, sources)
                                    kbHit = true
                                } else {
                                    ragNote = "📚 未命中 · "
                                }
                            } else {
                                ragNote = "📚 向量模型加载失败 · "
                            }
                        } else {
                            ragNote = "📚 知识库未索引 · "
                        }
                    } catch (t: Throwable) {
                        if (t is kotlinx.coroutines.CancellationException) throw t
                        ragNote = "📚 检索失败 · "
                    } finally {
                        // 检索完立刻释放 25MB 的向量模型，只留对话模型在内存里，避免 2GB 手表 OOM
                        try {
                            engine.unloadEmbedModel()
                        } catch (_: Throwable) {
                        }
                    }
                }

                // 联网搜索：知识库没有命中（或未开启知识库）且开启了联网时，用必应结果作为资料
                if (!kbHit && webSearchEnabled.value) {
                    val webNote = try {
                        val results = webSearch.search(
                            userText,
                            WebSearchConfig(searchProvider.value, searchApiKey.value, searchApiUrl.value),
                        )
                        if (results.isNotEmpty()) {
                            promptForModel = WebSearch.buildPrompt(userText, results)
                            "🌐 %d 条结果 · ".format(results.size)
                        } else {
                            "🌐 无结果 · "
                        }
                    } catch (t: Throwable) {
                        if (t is kotlinx.coroutines.CancellationException) throw t
                        "🌐 联网失败 · "
                    }
                    ragNote = webNote + ragNote
                }

                val sb = StringBuilder()
                val startNs = System.nanoTime()
                var tokenCount = 0
                engine.sendUserPrompt(promptForModel, predictLength = predictLength.value)
                    .onCompletion { withContext(Dispatchers.Main) { isGenerating.value = false } }
                    .collect { token ->
                        sb.append(token)
                        tokenCount++
                        val secs = (System.nanoTime() - startNs) / 1_000_000_000.0
                        val speed = tokenCount / secs.coerceAtLeast(0.001)
                        val (thinking, answer) = splitThinking(sb.toString())
                        withContext(Dispatchers.Main) {
                            messages[assistantIndex] =
                                ChatMessage(answer, isUser = false, thinking = thinking)
                            perfText.value = ragNote + "%.1f tok/s · %d 字".format(speed, tokenCount)
                        }
                    }
            } catch (t: Throwable) {
                if (t is kotlinx.coroutines.CancellationException) throw t
                withContext(Dispatchers.Main) {
                    errorText.value = "生成失败：${t.message ?: t::class.java.simpleName}"
                    isGenerating.value = false
                }
            } finally {
                if (wakeLock.isHeld) wakeLock.release()
            }
        }
    }

    /** 只保留最近 maxTurns 轮，丢弃最早的对话 */
    private fun trimHistory(extra: Int = 0) {
        val turns = maxTurns.value
        if (turns <= 0) return
        val limit = turns * 2 - extra
        if (messages.size > limit) {
            val drop = messages.size - limit
            repeat(drop) { messages.removeAt(0) }
        }
    }

    private fun cycleMaxTurns() {
        val options = MAX_TURNS_OPTIONS
        val current = options.indexOf(maxTurns.value).takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        maxTurns.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putInt(KEY_MAX_TURNS, next)
            .apply()
    }

    private fun stopGeneration() {
        if (::engine.isInitialized) {
            try {
                engine.cancelGeneration()
            } catch (_: Throwable) {
            }
        }
        generationJob?.cancel()
        generationJob = null
        isGenerating.value = false
        loading.value = false
    }

    private fun resetConversation() {
        generationJob?.cancel()
        generationJob = null
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                withContext(Dispatchers.Main) {
                    loading.value = true
                    loadingText.value = "正在重置…"
                    errorText.value = null
                }
                cleanupJob?.join()
                engineMutex.withLock {
                    // 生成可能还没完全停下，先等它收尾并卸载旧模型，再重新加载
                    prepareEngineForReload()
                    engine.loadModel(requireNotNull(currentModelPath), contextSize.value)
                }

                withContext(Dispatchers.Main) {
                    messages.clear()
                    isGenerating.value = false
                    loading.value = false
                    loadingText.value = ""
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    loading.value = false
                    errorText.value = "重置失败：${t.message ?: t::class.java.simpleName}"
                }
            }
        }
    }

    private fun cycleContextSize() {
        val options = CONTEXT_SIZE_OPTIONS
        val current = options.indexOf(contextSize.value).takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        contextSize.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putInt(KEY_CONTEXT_SIZE, next)
            .apply()
    }

    private fun cycleThreads() {
        val options = THREAD_OPTIONS
        val current = options.indexOf(threads.value).takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        threads.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putInt(KEY_THREADS, next)
            .apply()
    }

    private fun cyclePredictLength() {
        val options = PREDICT_OPTIONS
        val current = options.indexOf(predictLength.value).takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        predictLength.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putInt(KEY_PREDICT, next)
            .apply()
    }

    private fun applySampler() {
        if (!::engine.isInitialized) return
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                engineMutex.withLock {
                    // 只改参数，模型选择页（已卸载/未加载）时不去碰 native sampler
                    engine.setSamplerParams(
                        temperature.value,
                        topP.value,
                        40,
                        repeatPenalty.value,
                    )
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun cycleTemperature() {
        val options = TEMP_OPTIONS
        val current = options.indexOfFirst { kotlin.math.abs(it - temperature.value) < 0.001f }
            .takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        temperature.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putFloat(KEY_TEMP, next)
            .apply()
        applySampler()
    }

    private fun cycleTopP() {
        val options = TOP_P_OPTIONS
        val current = options.indexOfFirst { kotlin.math.abs(it - topP.value) < 0.001f }
            .takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        topP.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putFloat(KEY_TOP_P, next)
            .apply()
        applySampler()
    }

    private fun cycleRepeatPenalty() {
        val options = PENALTY_OPTIONS
        val current = options.indexOfFirst { kotlin.math.abs(it - repeatPenalty.value) < 0.001f }
            .takeIf { it >= 0 } ?: 0
        val next = options[(current + 1) % options.size]
        repeatPenalty.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putFloat(KEY_PENALTY, next)
            .apply()
        applySampler()
    }

    private fun updateSystemPrompt(value: String) {
        systemPrompt.value = value
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putString(KEY_SYSTEM_PROMPT, value)
            .apply()
        if (!::engine.isInitialized) return
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                engineMutex.withLock {
                    // 只有模型已加载并处在 ModelReady 时才立即生效；否则等下次选中模型时统一设置
                    if (engine.state.value is InferenceEngine.State.ModelReady) {
                        engine.setSystemPrompt(value.ifBlank { "You are a helpful assistant." })
                    }
                }
            } catch (_: Throwable) {
            }
        }
    }

    // ---------------- 本地知识库（RAG） ----------------

    private fun toggleKnowledgeBase() {
        if (kbBusy.value) return
        val next = !kbEnabled.value
        kbEnabled.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putBoolean(KEY_KB_ENABLED, next)
            .apply()
        if (next && kbChunks.value == 0) {
            kbStatus.value = "知识库为空：先放文档再点“重建索引”"
        }
    }

    private fun updateSearchConfig(provider: String, apiKey: String, apiUrl: String) {
        searchProvider.value = provider
        searchApiKey.value = apiKey
        searchApiUrl.value = apiUrl
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putString(KEY_SEARCH_PROVIDER, provider)
            .putString(KEY_SEARCH_API_KEY, apiKey)
            .putString(KEY_SEARCH_API_URL, apiUrl)
            .apply()
    }

    private fun toggleWebSearch() {
        val next = !webSearchEnabled.value
        webSearchEnabled.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putBoolean(KEY_WEB_SEARCH, next)
            .apply()
    }

    /** 只刷新文档数 / 索引状态，不重新计算向量 */
    private fun refreshKnowledgeStatus() {
        if (kbBusy.value) return
        lifecycleScope.launch(Dispatchers.IO) {
            val docs = kb.listDocs().size
            val meta = kb.readMeta()
            withContext(Dispatchers.Main) {
                if (kbBusy.value) return@withContext
                kbFiles.value = meta?.fileCount ?: 0
                kbChunks.value = meta?.chunkCount ?: 0
                kbStatus.value = if (meta != null && meta.chunkCount > 0) {
                    "已索引 ${meta.fileCount} 文件 / ${meta.chunkCount} 段 · 当前 $docs 个文件"
                } else {
                    "未索引 · 发现 $docs 个文件（.txt/.md 放 /sdcard/WearLlama/知识库）"
                }
            }
        }
    }

    /** 下载向量模型（首次约 25MB）-> 切块 -> 全部向量化 -> 写 index.bin */
    private fun rebuildKnowledgeBase() {
        if (kbBusy.value) return
        kbBusy.value = true
        kbStatus.value = "准备中…"
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val docs = kb.listDocs()
                if (docs.isEmpty()) {
                    runOnUiThread {
                        kbBusy.value = false
                        kbStatus.value = "没有文档：把 .txt/.md 放进 /sdcard/WearLlama/知识库"
                    }
                    return@launch
                }
                if (!::engine.isInitialized) {
                    engine = AiChat.getInferenceEngine(applicationContext)
                    waitUntilInitialized(engine)
                }
                // 建索引前先把对话模型卸掉（如果还挂着），避免两个模型同时驻留撑爆内存
                cleanupJob?.join()
                try {
                    engineMutex.withLock { prepareEngineForReload() }
                } catch (_: Throwable) {
                }
                val embedFile = kb.ensureEmbeddingModel { pct ->
                    runOnUiThread { if (kbBusy.value) kbStatus.value = "下载向量模型 $pct%" }
                }
                runOnUiThread { if (kbBusy.value) kbStatus.value = "加载向量模型…" }
                val dim = try {
                    engine.loadEmbedModel(embedFile.absolutePath)
                } catch (t: Throwable) {
                    try { engine.unloadEmbedModel() } catch (_: Throwable) {}
                    throw t
                }
                if (dim <= 0) throw IllegalStateException("向量模型加载失败")
                val meta = try {
                    kb.rebuild(
                        embed = { text -> engine.embed(text) },
                        onProgress = { done, total ->
                            runOnUiThread {
                                if (kbBusy.value) kbStatus.value = "索引中 $done/$total 段"
                            }
                        },
                    )
                } finally {
                    // 索引建完/失败都释放向量模型内存
                    try {
                        engine.unloadEmbedModel()
                    } catch (_: Throwable) {
                    }
                }
                runOnUiThread {
                    kbFiles.value = meta.fileCount
                    kbChunks.value = meta.chunkCount
                    kbBusy.value = false
                    kbStatus.value = if (meta.chunkCount > 0) {
                        "索引完成：${meta.fileCount} 文件 / ${meta.chunkCount} 段"
                    } else {
                        "文档内容为空，未生成索引"
                    }
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    kbBusy.value = false
                    kbStatus.value = "索引失败：${t.message ?: t::class.java.simpleName}"
                }
            }
        }
    }

    private fun toggleThinking() {
        val next = !thinkingEnabled.value
        thinkingEnabled.value = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putBoolean(KEY_THINKING, next)
            .apply()
    }

    override fun onStop() {
        // 熄屏 / 切后台时不取消生成，靠 PARTIAL_WAKE_LOCK 继续跑
        super.onStop()
    }

    override fun onDestroy() {
        generationJob?.cancel()
        modelLoadJob?.cancel()
        if (::engine.isInitialized) {
            try {
                engine.destroy()
            } catch (_: Throwable) {
            }
        }
        if (wakeLock.isHeld) wakeLock.release()
        super.onDestroy()
    }

    companion object {
        private const val PREFS_NAME = "wearllama"
        private const val KEY_CONTEXT_SIZE = "context_size"
        private const val KEY_THINKING = "thinking"
        private const val KEY_THREADS = "threads"
        private const val KEY_PREDICT = "predict_length"
        private const val KEY_TEMP = "temperature"
        private const val KEY_TOP_P = "top_p"
        private const val KEY_PENALTY = "repeat_penalty"
        private const val KEY_SYSTEM_PROMPT = "system_prompt"
        private const val KEY_MAX_TURNS = "max_turns"
        private const val KEY_KB_ENABLED = "kb_enabled"
        private const val KEY_WEB_SEARCH = "web_search"
        private const val KEY_SEARCH_PROVIDER = "search_provider"
        private const val KEY_SEARCH_API_KEY = "search_api_key"
        private const val KEY_SEARCH_API_URL = "search_api_url"
        private val MAX_TURNS_OPTIONS = listOf(2, 4, 6, 8, 12, 0)
        private val CONTEXT_SIZE_OPTIONS = listOf(1024, 2048, 4096, 8192, 16384)
        private val THREAD_OPTIONS = listOf(0, 2, 3, 4, 6, 8)
        private val PREDICT_OPTIONS = listOf(256, 512, 1024, 2048, 4096)
        private val TEMP_OPTIONS = listOf(0.1f, 0.3f, 0.5f, 0.7f, 0.9f, 1.2f)
        private val TOP_P_OPTIONS = listOf(0.5f, 0.7f, 0.85f, 0.95f, 1.0f)
        private val PENALTY_OPTIONS = listOf(1.0f, 1.05f, 1.1f, 1.15f, 1.2f)
    }
}

private enum class ScreenState { Picker, Chat }

data class ChatMessage(
    val text: String,
    val isUser: Boolean,
    val thinking: String = "",
)

/** 把 <think>…</think> 拆成 (思维链, 正文)。Qwen3 的模板会预填 <think>，输出里可能只有 </think> */
private fun splitThinking(raw: String): Pair<String, String> {
    val start = raw.indexOf("<think>")
    val end = raw.indexOf("</think>")
    return when {
        start >= 0 && end > start ->
            raw.substring(start + 7, end).trim() to raw.substring(end + 8).trimStart()
        start >= 0 && end < 0 -> raw.substring(start + 7).trim() to ""
        end >= 0 -> raw.substring(0, end).trim() to raw.substring(end + 8).trimStart()
        else -> "" to raw
    }
}

@Composable
private fun WearChatScreen(
    messages: List<ChatMessage>,
    loading: Boolean,
    loadingText: String,
    errorText: String?,
    isGenerating: Boolean,
    onMicTap: () -> Unit,
    onResetTap: () -> Unit,
    thinkingEnabled: Boolean = true,
    onThinkingTap: () -> Unit = {},
    predictLength: Int = 1024,
    onPredictTap: () -> Unit = {},
    perfText: String = "",
    maxTurns: Int = 6,
    onMaxTurnsTap: () -> Unit = {},
    inputText: String = "",
    onInputChange: (String) -> Unit = {},
    onSendTap: () -> Unit = {},
    onStopTap: () -> Unit = {},
) {
    val listState = rememberTransformingLazyColumnState()
    val clipboard = LocalClipboardManager.current
    val context = LocalContext.current
    val title = remember(loading, isGenerating) {
        when {
            loading -> "WearLlama"
            isGenerating -> "生成中…"
            else -> "就绪"
        }
    }

    AppScaffold(timeText = { TimeText() }) {
        ScreenScaffold(scrollState = listState) { contentPadding ->
            TransformingLazyColumn(
                state = listState,
                contentPadding = contentPadding,
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
                item { ListHeader { Text(title) } }

                if (perfText.isNotBlank()) {
                    item {
                        Text(
                            text = perfText,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                        )
                    }
                }

                if (loading) {
                    item { CircularProgressIndicator(modifier = Modifier.padding(8.dp)) }
                    item {
                        Text(
                            text = loadingText,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                        )
                    }
                }

                if (!errorText.isNullOrBlank()) {
                    item {
                        Text(
                            text = errorText,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                        )
                    }
                }

                items(messages) { msg ->
                    if (msg.thinking.isNotBlank()) {
                        Text(
                            text = "💭 " + msg.thinking,
                            textAlign = TextAlign.Start,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                        )
                    }
                    val prefix = if (msg.isUser) "我：" else "AI："
                    Column(modifier = Modifier.fillMaxWidth()) {
                        Text(
                            text = prefix + msg.text,
                            textAlign = if (msg.isUser) TextAlign.End else TextAlign.Start,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                        )
                        if (msg.text.isNotBlank()) {
                            Text(
                                text = "复制",
                                color = Color(0xFF80CBC4),
                                modifier = Modifier
                                    .clickable {
                                        clipboard.setText(AnnotatedString(msg.text))
                                        Toast.makeText(context, "已复制", Toast.LENGTH_SHORT).show()
                                    }
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                            )
                        }
                    }
                }

                item {
                    BasicTextField(
                        value = inputText,
                        onValueChange = onInputChange,
                        textStyle = TextStyle(color = Color.White),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 8.dp),
                        decorationBox = { inner ->
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(Color(0xFF2A2A2A), RoundedCornerShape(8.dp))
                                    .padding(8.dp),
                            ) {
                                if (inputText.isBlank()) {
                                    Text(
                                        "说点什么…",
                                        color = Color(0xFF888888),
                                    )
                                }
                                inner()
                            }
                        },
                    )
                }

                item {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Button(
                            onClick = onMicTap,
                            enabled = !loading && !isGenerating,
                            modifier = Modifier.weight(1f),
                        ) { Text("语音") }
                        Button(
                            onClick = onSendTap,
                            enabled = !loading && !isGenerating && inputText.isNotBlank(),
                            modifier = Modifier.weight(1f),
                        ) { Text("发送") }
                    }
                }

                if (isGenerating) {
                    item {
                        Button(
                            onClick = onStopTap,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                        ) { Text("停止生成") }
                    }
                }

                item {
                    Button(
                        onClick = onThinkingTap,
                        enabled = !loading && !isGenerating,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text(if (thinkingEnabled) "深度思考：开" else "深度思考：关") }
                }

                item {
                    Button(
                        onClick = onMaxTurnsTap,
                        enabled = !loading && !isGenerating,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text(if (maxTurns > 0) "记忆轮数：$maxTurns" else "记忆轮数：不限") }
                }

                item {
                    Button(
                        onClick = onPredictTap,
                        enabled = !loading && !isGenerating,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text("回复长度：$predictLength") }
                }

                item {
                    Button(
                        onClick = onResetTap,
                        enabled = !loading,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text("清空") }
                }
            }
        }
    }
}
