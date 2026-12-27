package com.gemmeh.wearllama.presentation

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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
    searchProvider: String = WebSearch.PROVIDER_BING,
    searchApiKey: String = "",
    searchApiUrl: String = "",
    onSearchConfigChange: (provider: String, apiKey: String, apiUrl: String) -> Unit = { _, _, _ -> },
) {
    val listState = rememberTransformingLazyColumnState()
    var editingSystemPrompt by remember { mutableStateOf(false) }
    var systemPromptDraft by remember { mutableStateOf(systemPrompt) }
    var editingSearchConfig by remember { mutableStateOf(false) }
    var providerDraft by remember { mutableStateOf(searchProvider) }
    var apiKeyDraft by remember { mutableStateOf(searchApiKey) }
    var apiUrlDraft by remember { mutableStateOf(searchApiUrl) }

    if (editingSystemPrompt) {
        AppScaffold {
            EditorPage(
                title = "系统提示词",
                onSave = {
                    onSystemPromptChange(systemPromptDraft)
                    editingSystemPrompt = false
                },
                onCancel = { editingSystemPrompt = false },
            ) {
                Text("给模型的系统指令（可留空）", fontSize = 12.sp)
                EditorField(
                    value = systemPromptDraft,
                    onValueChange = { systemPromptDraft = it },
                    modifier = Modifier.fillMaxWidth().heightIn(min = 110.dp),
                )
            }
        }
        return
    }

    if (editingSearchConfig) {
        AppScaffold {
            EditorPage(
                title = "联网搜索 API",
                onSave = {
                    onSearchConfigChange(providerDraft, apiKeyDraft.trim(), apiUrlDraft.trim())
                    editingSearchConfig = false
                },
                onCancel = { editingSearchConfig = false },
            ) {
                Button(
                    onClick = { providerDraft = WebSearch.nextProvider(providerDraft) },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("搜索源：${WebSearch.providerLabel(providerDraft)}", fontSize = 13.sp, textAlign = TextAlign.Center)
                }
                Text("点上面按钮切换：必应 / Tavily / Serper / SearXNG", fontSize = 11.sp)
                Text("API Key（必应可不填）", fontSize = 12.sp)
                EditorField(
                    value = apiKeyDraft,
                    onValueChange = { apiKeyDraft = it },
                    modifier = Modifier.fillMaxWidth(),
                )
                Text("API 地址（SearXNG 必填，其它留空用默认）", fontSize = 12.sp)
                EditorField(
                    value = apiUrlDraft,
                    onValueChange = { apiUrlDraft = it },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
        return
    }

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
                    Button(
                        onClick = {
                            providerDraft = searchProvider
                            apiKeyDraft = searchApiKey
                            apiUrlDraft = searchApiUrl
                            editingSearchConfig = true
                        },
                        enabled = activeDownloadModelId == null,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                    ) {
                        Text("联网 API：${WebSearch.providerLabel(searchProvider)}")
                    }
                }

                item {
                    Text(
                        text = if (webSearchEnabled) "知识库未命中时联网搜索后回答"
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
}

@Composable
private fun EditorPage(
    title: String,
    onSave: () -> Unit,
    onCancel: () -> Unit,
    content: @Composable ColumnScope.() -> Unit,
) {
    BackHandler(onBack = onCancel)
    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        Column(
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier
                .fillMaxSize()
                .imePadding()
                .verticalScroll(rememberScrollState())
                .padding(start = 24.dp, end = 24.dp, top = 32.dp, bottom = 36.dp),
        ) {
            Text(title, fontSize = 15.sp, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth())
            content()
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Button(onClick = onSave, modifier = Modifier.weight(1f)) {
                    Text("保存", fontSize = 13.sp)
                }
                Button(onClick = onCancel, modifier = Modifier.weight(1f)) {
                    Text("取消", fontSize = 13.sp)
                }
            }
        }
    }
}

@Composable
private fun EditorField(
    value: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    BasicTextField(
        value = value,
        onValueChange = onValueChange,
        textStyle = TextStyle(color = Color.White, fontSize = 13.sp),
        cursorBrush = SolidColor(Color.White),
        modifier = modifier
            .background(Color(0xFF202020))
            .border(1.dp, Color(0xFF666666))
            .padding(8.dp),
    )
}
