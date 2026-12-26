package com.gemmeh.wearllama.presentation

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.wear.compose.foundation.lazy.TransformingLazyColumn
import androidx.wear.compose.foundation.lazy.items
import androidx.wear.compose.foundation.lazy.rememberTransformingLazyColumnState
import androidx.wear.compose.material3.AppScaffold
import androidx.wear.compose.material3.Button
import androidx.wear.compose.material3.ListHeader
import androidx.wear.compose.material3.ScreenScaffold
import androidx.wear.compose.material3.Text
import androidx.wear.compose.material3.TimeText

@Composable
fun ModelPickerScreen(
    models: List<ModelSpec>,
    modelStates: Map<String, ModelUiState>,
    activeDownloadModelId: String?,
    pickerMessage: String?,
    onModelTap: (String) -> Unit,
    onImportTap: () -> Unit = {},
    contextSize: Int = 8192,
    onContextSizeTap: () -> Unit = {},
    threads: Int = 0,
    onThreadsTap: () -> Unit = {},
    temperature: Float = 0.7f,
    onTemperatureTap: () -> Unit = {},
    topP: Float = 0.95f,
    onTopPTap: () -> Unit = {},
    repeatPenalty: Float = 1.0f,
    onRepeatPenaltyTap: () -> Unit = {},
    systemPrompt: String = "",
    onSystemPromptChange: (String) -> Unit = {},
) {
    val listState = rememberTransformingLazyColumnState()
    var editingSystemPrompt by remember { mutableStateOf(false) }
    var systemPromptDraft by remember { mutableStateOf(systemPrompt) }

    AppScaffold(timeText = { TimeText() }) {
        ScreenScaffold(scrollState = listState) { contentPadding ->
            TransformingLazyColumn(
                state = listState,
                contentPadding = contentPadding,
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
                item {
                    ListHeader {
                        Text("Pick a model")
                    }
                }

                if (!pickerMessage.isNullOrBlank()) {
                    item {
                        Text(
                            text = pickerMessage,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                        )
                    }
                }

                item {
                    Button(
                        onClick = onImportTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Scan /sdcard/WearLlama")
                    }
                }

                item {
                    Button(
                        onClick = onContextSizeTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Context: $contextSize tokens (tap to change)")
                    }
                }

                item {
                    Button(
                        onClick = onThreadsTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(
                            if (threads > 0) "CPU threads: $threads (tap to change)"
                            else "CPU threads: auto (tap to change)"
                        )
                    }
                }

                item {
                    Button(
                        onClick = onTemperatureTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Temperature: %.2f".format(temperature))
                    }
                }

                item {
                    Button(
                        onClick = onTopPTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Top-P: %.2f".format(topP))
                    }
                }

                item {
                    Button(
                        onClick = onRepeatPenaltyTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Repeat penalty: %.2f".format(repeatPenalty))
                    }
                }

                item {
                    Button(
                        onClick = {
                            systemPromptDraft = systemPrompt
                            editingSystemPrompt = true
                        },
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(
                            if (systemPrompt.isBlank()) "System prompt: none (tap to edit)"
                            else "System prompt: ${systemPrompt.take(16)}…"
                        )
                    }
                }

                items(models, key = { it.id }) { model ->
                    val state = modelStates[model.id] ?: ModelUiState.NotDownloaded
                    val statusText = when (state) {
                        is ModelUiState.NotDownloaded -> "Not downloaded ↓"
                        is ModelUiState.Downloaded -> "Downloaded ✓"
                        is ModelUiState.Downloading -> "Downloading ${state.percent}%"
                        is ModelUiState.Error -> state.message
                    }
                    val enabled = activeDownloadModelId == null || activeDownloadModelId == model.id

                    Button(
                        onClick = { onModelTap(model.id) },
                        enabled = enabled,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("${model.displayName}\n${model.approximateSizeLabel}\n$statusText")
                    }
                }
            }
        }
    }

    if (editingSystemPrompt) {
        Dialog(onDismissRequest = { editingSystemPrompt = false }) {
            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth().padding(8.dp),
            ) {
                BasicTextField(
                    value = systemPromptDraft,
                    onValueChange = { systemPromptDraft = it },
                    textStyle = androidx.compose.ui.text.TextStyle(color = Color.White),
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = {
                        onSystemPromptChange(systemPromptDraft)
                        editingSystemPrompt = false
                    }) {
                        Text("Save")
                    }
                    Button(onClick = { editingSystemPrompt = false }) {
                        Text("Cancel")
                    }
                }
            }
        }
    }
}
