# WearLlama

在 Wear OS 手表上**完全离线**运行的本地大模型聊天助手：llama.cpp 原生推理 + 中文优化 + 本地知识库（RAG）。2GB 内存的手表也能跑，实测机型 Galaxy Watch 7。

---

## 功能

### 1. 本地推理（完全离线）
- 基于 llama.cpp（跟随最新 master），支持 Qwen3 等新架构的 GGUF 模型；推理全部在手表 CPU 上本机完成，断网可用
- 多轮对话 + **流式输出**（逐 token 显示），并实时显示生成速度（tok/s）和字数
- **深度思考开关**：走 chat template 的 `enable_thinking`，会把 `<think>…</think>` 思维链单独拆出来以 💭 显示（Qwen3 等推理模型适用）
- 生成中可「**停止生成**」；「**清空**」重置对话并重新加载模型
- 每条回复带「**复制**」按钮
- 熄屏 / 切后台时靠 `PARTIAL_WAKE_LOCK` 继续生成，不会中断
- 输入方式：**系统语音识别**（「语音」按钮）+ 屏幕键盘输入（「说点什么…」输入框）

### 2. 模型管理
- 内置 3 个按需从 Hugging Face 下载的模型（下载带进度条，熄屏不中断）：

  | 模型 | 来源 | 大小 |
  |---|---|---|
  | Gemmeh 1B Q2_K | [Ni-co-la-s/gemmeh-it-GGUF](https://huggingface.co/Ni-co-la-s/gemmeh-it-GGUF) | ~457 MB |
  | SmolLM2 360M Instruct Q8 | [lmstudio-community](https://huggingface.co/lmstudio-community/SmolLM2-360M-Instruct-GGUF) | ~386 MB |
  | Gemma 3 1B Instruct Q2_K_L | [unsloth](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) | ~690 MB |

- **本地模型**：把任意 `.gguf` 放进 `/sdcard/WearLlama/`，点「扫描 /sdcard/WearLlama」即可出现在列表里（显示为本地模型，带文件大小）
- 列表里能看到每个模型的状态：未下载 / 下载中百分比 / 已下载 / 加载失败原因
- 加载失败会显示**真实报错**（只有模型架构确实不支持时才提示“该模型不支持”）；从聊天页返回后可直接再点别的模型，不需要杀进程

### 3. 本地知识库（RAG）
让 1B 小模型能回答训练数据里没有的内容，不用换模型、不用微调，离线可用。
- **放文档**：把 `.txt` / `.md`（UTF-8，单文件 ≤ 1.5MB）丢进 `/sdcard/WearLlama/知识库/` —— App 启动时会**自动新建**这个文件夹；同时兼容旧目录 `/sdcard/WearLlama/kb/` 和内部 `filesDir/kb/`
- **建索引**：模型选择页「本地知识库」→ 点「**重建知识库索引**」
  - 首次自动下载中文向量模型 `bge-small-zh-v1.5-q8_0.gguf`（约 25MB，512 维，CLS pooling）到 `filesDir/embed/`
    - 下载源优先走国内可访问的镜像 `hf-mirror.com`，失败再回退 `huggingface.co`
    - 网络实在不通时也可以手动放置：把 `bge-small-zh-v1.5-q8_0.gguf` 推到 `/sdcard/WearLlama/`（或 `/sdcard/WearLlama/知识库/`），再点「重建知识库索引」会自动识别并拷贝，不再联网下载
  - 按中文标点 / 换行分句切块：每块 ≤ 240 字、相邻块重叠 40 字、最多 1500 段（约 36 万字，按文件公平分配配额，不会让前面的大文件把额度吃光）
  - 逐块向量化（走 llama.cpp 原生 embedding），进度显示 `索引中 x/y 段`
  - **流式索引（v2）**：一次只读一个文件、只留一个块，边算向量边写 `index.bin`，不再把全部文档/全部向量同时堆在内存里；建索引前会先卸掉对话模型，建完立即释放向量模型，避免 2GB 手表 OOM
  - 索引存到 `filesDir/kb/index.bin`（含来源文件名、正文、512 维向量），重启直接可用
- **检索问答**：打开「**知识库问答：开**」后正常提问
  - 检索时顺序扫描索引文件（不把整库读进内存）→ 余弦相似度取 top-3（阈值 0.35，低于阈值视为未命中）；检索完立刻卸载向量模型再开始生成
  - 命中：把资料拼成 `【知识库资料】…【回答要求】只根据资料回答，资料里没有就回答“知识库里没有相关内容”，不要编造…问题：…` 发给模型，回复上方显示 `📚 x 段（来源文件）`
  - 未命中：按普通聊天回答，并显示 `📚 未命中`
- 「**刷新知识库状态**」只重新统计文件数 / 读索引头，不重算向量；改了文档需要重新点「重建知识库索引」
- 文档、索引、向量、检索全部在手表本地完成，不上传任何数据

### 4. 可调参数（全部持久化保存，重启保留）
| 设置 | 可选项 |
|---|---|
| 上下文长度 | 1024 / 2048 / 4096 / 8192 / 16384 tokens |
| 线程数 | 自动 / 2 / 3 / 4 / 6 / 8 |
| 回复长度 | 256 / 512 / 1024 / 2048 / 4096 |
| 温度 | 0.1 / 0.3 / 0.5 / 0.7 / 0.9 / 1.2 |
| Top-p | 0.5 / 0.7 / 0.85 / 0.95 / 1.0 |
| 重复惩罚 | 1.0 / 1.05 / 1.1 / 1.15 / 1.2 |
| 记忆轮数 | 2 / 4 / 6 / 8 / 12 / 不限（超出自动丢弃最早的对话） |
| 深度思考 | 开 / 关 |
| 系统提示词 | 任意文本（模型选择页弹窗编辑，加载模型时立即生效） |

### 5. 界面
- **模型选择页**：模型列表与下载状态、上述参数循环切换、系统提示词编辑、「本地知识库」区（开关 / 重建索引 / 刷新 / 状态文字）、「扫描 /sdcard/WearLlama」
- **聊天页**：标题栏（就绪 / 生成中…）、性能条（📚 引用来源 · tok/s · 字数）、消息列表（我：/ AI：、💭 思维链、复制）、输入框、语音 / 发送 / 停止生成、深度思考、记忆轮数、回复长度、清空

---

## 怎么用

1. **放模型**：装好 App 后选内置模型直接下载；或者自己找 `.gguf` 用 `adb push xxx.gguf /sdcard/WearLlama/` 后点「扫描」
2. **（可选）建知识库**：
   ```bash
   adb push 我的笔记.md /sdcard/WearLlama/知识库/
   ```
   然后在模型选择页点「重建知识库索引」→ 完成后点「知识库问答：开」
3. **开始聊天**：选一个模型进聊天页，点「语音」说话或直接在输入框打字，点「发送」
4. 回复太长/卡住可点「停止生成」；要换话题点「清空」（会重新加载模型）；换模型按返回键回列表即可

---

## 已知限制
- 1B 以下的小模型能力有限（知识面、算术、长文理解都弱），建议配合知识库或系统提示词使用；想聊天聪明一点优先 Gemma 3 1B
- 纯 CPU 推理（未接 GPU / NPU delegate），速度取决于手表 SoC 和线程数
- 2GB 内存的手表建议把上下文设为 2048 或 4096；上下文越长内存占用越大，8192 以上容易 OOM
- 知识库只支持 UTF-8 的 `.txt` / `.md`；PDF、Word、图片表格需要先转成文字再放进去
- 知识库最多 1500 段，单文件 ≤ 1.5MB，超出部分会被忽略
- 多轮对话里历史消息会保留当时注入的知识库资料，会占用上下文，聊久了记得「清空」
- 这是个人 POC，不是精雕细琢的商业产品

---

## 构建 & 运行

### 环境要求
- Android Studio
- Android NDK `27.2.12479018`、CMake `3.22.1`（SDK Manager 里装）
- Wear OS 手表或 Android Studio 的 Wear OS 模拟器（ABI：armeabi-v7a；debug 另带 x86_64）

### 获取代码
```bash
git clone https://github.com/bztxdy666/wear.git
cd wear
```
llama.cpp 不需要预下载：首次构建 / CI 会自动把 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 最新 master 拉进 `app/src/main/cpp/llama.cpp`（也可以手动 `git clone --depth 1` 到该目录）。

### 在 Android Studio 里
1. 打开项目，等 Gradle sync
2. 通过无线 ADB 连接手表，或在 Device Manager 里启动 Wear OS 模拟器
3. 点 Run

首次构建会从源码编译 llama.cpp，比较慢；之后的增量构建很快。

### 权限
`INTERNET`（下载模型/向量模型）、`MANAGE_EXTERNAL_STORAGE`（读写 /sdcard/WearLlama 下的模型和知识库）、`WAKE_LOCK`（生成/下载时防熄屏中断）

---

## 致谢 / 来源
- 原生推理层来自 llama.cpp 的 `examples/llama.android/` 示例，并做了本地修改：可调 `n_ctx` 传入 `prepare()`、用 `common_chat_templates_apply` + `enable_thinking` 构建 prompt、以及新增的 embedding JNI（本地知识库用）
- Wear OS 界面、模型下载器、模型选择器最初借助 codex 编写
- Gemmeh 是原作者的自练玩具模型：[Ni-co-la-s/gemmeh](https://github.com/Ni-co-la-s/gemmeh)
- 本地知识库（RAG）与后续修复由本项目补充：`KnowledgeBase.kt`、embedding JNI、`MainActivity` 检索注入与模型重载修复