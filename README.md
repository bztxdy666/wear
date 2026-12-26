# WearLlama

A small side project: a Wear OS app that runs a local LLM directly on a smartwatch via llama.cpp, with multi-turn chat and streaming output.

Tested on an Android Studio Wear OS emulator and on a Galaxy Watch 7 (2GB RAM), as visible in the video below.


https://github.com/user-attachments/assets/f6433d1f-cf41-40b2-8844-7d08879f3920


## What's in it

Three models are available, downloaded on demand from Hugging Face:

| Model | Source | Size |
|---|---|---|
| Gemmeh 1B Q2_K | [Ni-co-la-s/gemmeh-it-GGUF](https://huggingface.co/Ni-co-la-s/gemmeh-it-GGUF) | ~430 MB |
| SmolLM2 360M Instruct Q8 | [lmstudio-community](https://huggingface.co/lmstudio-community/SmolLM2-360M-Instruct-GGUF) | ~390 MB |
| Gemma 3 1B Instruct Q2_K_L | [unsloth](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) | ~690 MB |

Gemmeh is my own toy model, trained from scratch based on Gemma3 architecture. Project repo: [Ni-co-la-s/gemmeh](https://github.com/Ni-co-la-s/gemmeh).

Native engine: upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (latest master, so newer architectures like Qwen3 work). `app/src/main/cpp/ai_chat.cpp` is a vendored copy of `examples/llama.android/.../ai_chat.cpp` with two local patches: an adjustable `n_ctx` passed into `prepare()`, and prompt building via `common_chat_templates_apply` with `enable_thinking` (the "思考" toggle).

Note: the old Gemmeh model relied on a custom llama.cpp fork and is no longer supported.

Input is via the system speech recognizer (keyboard as backup).

## Origin

The native inference layer is copied near-verbatim from llama.cpp's `examples/llama.android/` sample. 
The Wear OS UI, the model downloader, and the picker were written with the help of codex.

This is a personal POC, not a polished product.

## Build & run

### Requirements
- Android Studio 
- Android NDK 27.2.12479018 and CMake 3.22.1 (install via SDK Manager)
- A Watch with WearOS or the Android Studio Wear OS emulator

### Clone

```bash
git clone --recursive https://github.com/Ni-co-la-s/WearLlama.git
cd WearLlama
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

### Open in Android Studio
1. Open the project. Let Gradle sync.
2. Connect yyour watch over wireless ADB, or start a Wear OS emulator from Device Manager.
3. Hit Run.

The first APK build takes longer because llama.cpp builds from source. Incremental builds afterwards are fast.

### Use it
- Launch the app on the watch.
- Pick a model. If it's not downloaded yet, it downloads from Hugging Face.
- Once loaded, tap the Speak button. The model streams tokens back into the conversation.
- "Reset" clears the current conversation. Closing and reopening the app returns you to the picker.

## 本地知识库（RAG）

给 1B 模型外挂一个本地知识库，让它可以回答训练数据里没有的内容（模型本身不用换、不用微调）。

### 怎么用
1. **放文档**：把 `.txt` / `.md`（UTF-8，单文件 ≤ 1.5MB）放到 `/sdcard/WearLlama/知识库/`，例如
   ```bash
   adb push 我的笔记.md /sdcard/WearLlama/知识库/
   ```
   App 启动时会自动新建「知识库」文件夹，把文件丢进去就行；也可以放 `filesDir/kb/`（App 私有目录），旧目录 `/sdcard/WearLlama/kb/` 也会被一起扫描。
2. **建索引**：打开 App → 模型选择页 → 「本地知识库」→ 点 **重建知识库索引**。
   - 首次会自动下载向量模型 `bge-small-zh-v1.5-q8_0.gguf`（约 25MB，512 维，中文）到 `filesDir/embed/`；
   - 然后切块（每块 ≤ 240 字，重叠 40 字）并逐块向量化，进度显示为 `索引中 x/y 段`；
   - 索引保存在 `filesDir/kb/index.bin`，下次启动直接可用，不需要重新计算。
3. **开启问答**：点 **知识库问答：开**，然后选一个对话模型进入聊天。
   - 每次提问先做向量余弦检索，取最相似的 top-3 块（相似度 ≥ 0.35）；
   - 命中后自动把资料拼进本次提问（`【知识库资料】…【回答要求】…问题：…`），聊天区上方会显示 `📚 x 段（来源文件）`；
   - 没命中就按普通聊天回答（状态会显示 `📚 未命中`）。

### 说明 / 限制
- 检索是纯本地暴力余弦（块数上限 1500，内存里约几 MB），手表上单次查询几十毫秒量级。
- 改了文档后需要重新点一次「重建索引」；「刷新知识库状态」只重新统计文件数，不重算向量。
- 嵌入模型与对话模型同时驻留，额外内存 ≈ 25MB 权重 + 少量上下文；2GB 内存的手表如果吃紧，把对话「上下文」调到 2048/4096 即可。
- 每次提问把「当前问题 + 检索到的资料」拼成一条消息发给模型；历史多轮对话仍由 llama.cpp 的 chat template 维护（历史里会保留当时注入的资料、占用上下文，聊久了记得 Reset）。
