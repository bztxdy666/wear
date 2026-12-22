package com.gemmeh.wearllama.presentation

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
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
) {
    val listState = rememberTransformingLazyColumnState()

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
}
