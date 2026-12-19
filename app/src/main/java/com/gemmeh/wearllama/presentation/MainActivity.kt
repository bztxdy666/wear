package com.gemmeh.wearllama.presentation

import android.content.Intent
import android.os.Bundle
import android.os.PowerManager
import android.speech.RecognizerIntent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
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
import com.gemmeh.wearllama.presentation.theme.WearLlamaTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : ComponentActivity() {
    private val modelLoadViewModel: ModelLoadViewModel by viewModels()

    private val messages = mutableStateListOf<ChatMessage>()
    private val loading = mutableStateOf(false)
    private val loadingText = mutableStateOf("")
    private val errorText = mutableStateOf<String?>(null)
    private val isGenerating = mutableStateOf(false)
    private val pickerMessage = mutableStateOf<String?>(null)
    private val screen = mutableStateOf<ScreenState>(ScreenState.Picker)

    private lateinit var engine: InferenceEngine
    private var currentModelId: String? = null
    private var currentModelPath: String? = null
    private var generationJob: Job? = null
    private var modelLoadJob: Job? = null

    private lateinit var wakeLock: PowerManager.WakeLock

    private val speechLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val spoken = result.data
                ?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                ?.firstOrNull()
                ?.trim()
                .orEmpty()
            if (spoken.isNotEmpty()) sendUserPrompt(spoken)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pm = getSystemService(POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WearLlama:InferenceWakeLock")

        setContent {
            val modelUi by modelLoadViewModel.uiState.collectAsState()
            WearLlamaTheme {
                when (screen.value) {
                    ScreenState.Picker -> ModelPickerScreen(
                        models = modelUi.models,
                        modelStates = modelUi.modelStates,
                        activeDownloadModelId = modelUi.activeDownloadModelId,
                        pickerMessage = pickerMessage.value,
                        onModelTap = { modelId -> onModelSelected(modelId) },
                        onImportTap = { requestStorageAndScan() },
                    )

                    ScreenState.Chat -> WearChatScreen(
                        messages = messages,
                        loading = loading.value,
                        loadingText = loadingText.value,
                        errorText = errorText.value,
                        isGenerating = isGenerating.value,
                        onMicTap = { launchSpeechRecognizer() },
                        onResetTap = { resetConversation() },
                    )
                }
            }
        }
    }

    private fun onModelSelected(modelId: String) {
        if (modelLoadViewModel.isDownloadInProgress()) return
        pickerMessage.value = null
        modelLoadViewModel.clearModelError(modelId)
        modelLoadJob?.cancel()

        modelLoadJob = lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (!::engine.isInitialized) {
                    engine = AiChat.getInferenceEngine(applicationContext)
                    waitUntilInitialized(engine)
                }

                val modelPath = modelLoadViewModel.prepareModel(modelId)

                withContext(Dispatchers.Main) {
                    loading.value = true
                    loadingText.value = "Loading model..."
                    errorText.value = null
                    screen.value = ScreenState.Chat
                }

                engine.loadModel(modelPath)
                currentModelId = modelId
                currentModelPath = modelPath

                withContext(Dispatchers.Main) {
                    loading.value = false
                    loadingText.value = ""
                    errorText.value = null
                    messages.clear()
                    isGenerating.value = false
                    pickerMessage.value = null
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    val currentState = modelLoadViewModel.uiState.value.modelStates[modelId]
                    if (currentState !is ModelUiState.Error) {
                        modelLoadViewModel.markLoadError(modelId, "Model not supported")
                        pickerMessage.value = "Model not supported"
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

    private fun launchSpeechRecognizer() {
        if (loading.value || isGenerating.value) return
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault())
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Speak now")
        }
        speechLauncher.launch(intent)
    }

    private val storageLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                modelLoadViewModel.refreshAllStates()
                pickerMessage.value = "Scanning /sdcard/WearLlama ..."
            } else {
                pickerMessage.value = "Storage permission denied"
            }
        }

    private fun requestStorageAndScan() {
        if (modelLoadViewModel.isDownloadInProgress()) return
        val hasPermission = checkSelfPermission(android.Manifest.permission.MANAGE_EXTERNAL_STORAGE) ==
            android.content.pm.PackageManager.PERMISSION_GRANTED
        if (!hasPermission) {
            try {
                val intent = Intent(
                    android.provider.Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    android.net.Uri.parse("package:$packageName"),
                )
                startActivity(intent)
                pickerMessage.value = "Grant file access, then tap Scan again"
            } catch (t: Throwable) {
                storageLauncher.launch(android.Manifest.permission.READ_EXTERNAL_STORAGE)
            }
        } else {
            modelLoadViewModel.refreshAllStates()
            pickerMessage.value = "Scanning /sdcard/WearLlama ..."
        }
    }

    private fun sendUserPrompt(userText: String) {
        generationJob?.cancel()
        messages.add(ChatMessage(userText, isUser = true))
        val assistantIndex = messages.size
        messages.add(ChatMessage("", isUser = false))
        isGenerating.value = true
        errorText.value = null

        generationJob = lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (!wakeLock.isHeld) wakeLock.acquire(10 * 60 * 1000L)
                val sb = StringBuilder()
                engine.sendUserPrompt(userText, predictLength = 128)
                    .onCompletion { withContext(Dispatchers.Main) { isGenerating.value = false } }
                    .collect { token ->
                        sb.append(token)
                        withContext(Dispatchers.Main) {
                            messages[assistantIndex] = ChatMessage(sb.toString(), isUser = false)
                        }
                    }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    errorText.value = "Generation failed: ${t.message ?: t::class.java.simpleName}"
                    isGenerating.value = false
                }
            } finally {
                if (wakeLock.isHeld) wakeLock.release()
            }
        }
    }

    private fun resetConversation() {
        generationJob?.cancel()
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                withContext(Dispatchers.Main) {
                    loading.value = true
                    loadingText.value = "Resetting..."
                    errorText.value = null
                }

                engine.cleanUp()
                engine.loadModel(requireNotNull(currentModelPath))

                withContext(Dispatchers.Main) {
                    messages.clear()
                    isGenerating.value = false
                    loading.value = false
                    loadingText.value = ""
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    loading.value = false
                    errorText.value = "Reset failed: ${t.message ?: t::class.java.simpleName}"
                }
            }
        }
    }

    override fun onStop() {
        generationJob?.cancel()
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
}

private enum class ScreenState { Picker, Chat }

data class ChatMessage(
    val text: String,
    val isUser: Boolean,
)

@Composable
private fun WearChatScreen(
    messages: List<ChatMessage>,
    loading: Boolean,
    loadingText: String,
    errorText: String?,
    isGenerating: Boolean,
    onMicTap: () -> Unit,
    onResetTap: () -> Unit,
) {
    val listState = rememberTransformingLazyColumnState()
    val title = remember(loading, isGenerating) {
        when {
            loading -> "WearLlama"
            isGenerating -> "Generating..."
            else -> "Ready"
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
                    val prefix = if (msg.isUser) "You: " else "AI: "
                    Text(
                        text = prefix + msg.text,
                        textAlign = if (msg.isUser) TextAlign.End else TextAlign.Start,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    )
                }

                item {
                    Button(
                        onClick = onMicTap,
                        enabled = !loading && !isGenerating,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text("Speak") }
                }

                item {
                    Button(
                        onClick = onResetTap,
                        enabled = !loading,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) { Text("Reset") }
                }
            }
        }
    }
}
