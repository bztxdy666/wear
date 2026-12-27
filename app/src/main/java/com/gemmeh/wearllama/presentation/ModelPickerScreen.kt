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
    kbEnabled: Boolean = false,
    onKbToggle: () -> Unit = {},
    kbBusy: Boolean = false,
    kbStatus: String = "",
    onKbRebuild: () -> Unit = {},
    onKbRefresh: () -> Unit = {},
    webSearchEnabled: Boolean = false,
    onWebSearchToggle: () -> Unit = {},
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
                        Text("选择模型")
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
                        Text("扫描 /sdcard/WearLlama")
                    }
                }

                item {
                    Button(
                        onClick = onContextSizeTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("上下文：$contextSize tokens（点击切换）")
                    }
                }

                item {
                    Button(
                        onClick = onThreadsTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(
                            if (threads > 0) "CPU 线程：$threads（点击切换）"
                            else "CPU 线程：自动（点击切换）"
                        )
                    }
                }

                item {
                    Button(
                        onClick = onTemperatureTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("温度：%.2f".format(temperature))
                    }
                }

                item {
                    Button(
                        onClick = onTopPTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("Top-P：%.2f".format(topP))
                    }
                }

                item {
                    Button(
                        onClick = onRepeatPenaltyTap,
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("重复惩罚：%.2f".format(repeatPenalty))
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
                            if (systemPrompt.isBlank()) "系统提示词：无（点击编辑）"
                            else "系统提示词：${systemPrompt.take(16)}…"
                        )
                    }
                }

                item {
                    ListHeader {
                        Text("本地知识库")
                    }
                }

                item {
                    Button(
                        onClick = onKbToggle,
                        enabled = !kbBusy && activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(if (kbEnabled) "知识库问答：开" else "知识库问答：关")
                    }
                }

                item {
                    Button(
                        onClick = onKbRebuild,
                        enabled = !kbBusy && activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(if (kbBusy) "正在处理…" else "重建知识库索引")
                    }
                }

                item {
                    Button(
                        onClick = onKbRefresh,
                        enabled = !kbBusy && activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("刷新知识库状态")
                    }
                }

                if (kbStatus.isNotBlank()) {
                    item {
                        Text(
                            text = kbStatus,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                        )
                    }
                }

                item {
                    ListHeader {
                        Text("联网")
                    }
                }

                item {
                    Button(
                        onClick = onWebSearchToggle,
                        enabled = !kbBusy && activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text(if (webSearchEnabled) "联网搜索：开" else "联网搜索：关")
                    }
                }

                item {
                    Text(
                        text = if (webSearchEnabled) "知识库未命中时用必应搜索结果回答"
                        else "打开后可在知识库未命中时联网搜索",
                        textAlign = TextAlign.Center,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                    )
                }

                item {
                    ListHeader {
                        Text("模型")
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
                        Text("保存")
                    }
                    Button(onClick = { editingSystemPrompt = false }) {
                        Text("取消")
                    }
                }
            }
        }
    }
}
