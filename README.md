# WearLlama

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

在 Wear OS 手表上**本地离线**运行的大模型聊天助手：llama.cpp 原生推理 + 本地知识库（RAG），可选联网搜索。2GB 内存的手表也能跑，实测机型 Galaxy Watch 7。

## 功能亮点

- **纯本地推理**：基于 llama.cpp，支持 Qwen3 等新架构 GGUF；断网可用，数据不出手表
- **流式对话**：逐 token 显示 + tok/s、字数统计；支持停止生成、复制回复、系统语音输入
- **深度思考开关**：适配 Qwen3 等模型的 `enable_thinking`，思维链单独显示
- **模型管理**：内置模型按需下载 + 本地任意 `.gguf` 模型（放 `/sdcard/WearLlama/` 后点「扫描」）
- **本地知识库（RAG）**：把 `.txt` / `.md` 丢进 `/sdcard/WearLlama/知识库/`，建好索引后提问会自动检索资料并作答
- **联网搜索（可选）**：模型选择页打开「联网搜索：开」，知识库未命中时联网搜索资料再回答（支持必应 RSS / 填 API 的 Tavily / Serper / SearXNG，显示 `🌐 n 条结果`）
- **可调参数**：上下文长度、线程数、回复长度、温度、Top-p、重复惩罚、记忆轮数、系统提示词，全部持久化保存

## 内置模型

| 模型 | 来源 | 大小 |
|---|---|---|
| Gemmeh 1B Q2_K | [Ni-co-la-s/gemmeh-it-GGUF](https://huggingface.co/Ni-co-la-s/gemmeh-it-GGUF) | ~457 MB |
| SmolLM2 360M Instruct Q8 | [lmstudio-community](https://huggingface.co/lmstudio-community/SmolLM2-360M-Instruct-GGUF) | ~386 MB |
| Gemma 3 1B Instruct Q2_K_L | [unsloth](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) | ~690 MB |

也可以自己找 `.gguf`：`adb push xxx.gguf /sdcard/WearLlama/`，在模型选择页点「扫描 /sdcard/WearLlama」即可。

## 本地知识库（RAG）

让 1B 小模型回答训练数据里没有的内容，不换模型、不微调、离线可用。

- **放文档**：UTF-8 的 `.txt` / `.md`（直接放在 `/sdcard/WearLlama/知识库/` 这一层，App 启动自动新建该目录）
- **建索引**：模型选择页「本地知识库」→「重建知识库索引」
  - 向量模型 `bge-small-zh-v1.5-q8_0.gguf`（约 25MB，512 维，中文）首次自动下载：优先国内镜像 `hf-mirror.com`，失败回退 `huggingface.co`；也可手动推到 `/sdcard/WearLlama/` 自动识别
  - 中文按句切块：每块 ≤240 字、块间重叠 40 字，最多 1500 段（约 36 万字），按文件公平分配额度
  - **流式索引**：边切块边算向量边写 `index.bin`，内存占用与文档总量无关；建索引前卸载对话模型，建完释放向量模型，避免 2GB 手表 OOM
- **问答**：打开「知识库问答：开」后正常提问；检索时流式扫描索引取 top-3（余弦阈值 0.35），检索完立即释放向量模型再生成；回复上方显示 `📚 x 段（来源文件）`
- 文档、索引、向量、检索全部在手表本地完成


### 联网搜索（可选）

模型选择页 →「联网」→「联网搜索：开」。

- 回答顺序：先按知识库检索（如果「知识库问答」开着）；**只有知识库未命中 / 未开启 / 未索引时**才会联网搜索，不会覆盖知识库命中的结果
- 搜索源（模型选择页「联网 API」里切换，配置保存在本地）：
  - **必应 RSS**（默认，免 key）：`cn.bing.com` 的 RSS 结果
  - **Tavily**：填 API Key，可选填 API 地址（默认 `https://api.tavily.com/search`）
  - **Serper**：填 API Key，可选填 API 地址（默认 `https://google.serper.dev/search`）
  - **SearXNG**：填自己的实例地址（如 `https://searx.example.com`），API Key 可选
  - 取前 3 条标题 + 摘要 + 链接，拼成 `【联网搜索结果】` 发给模型，要求标注引用来源
- 状态栏会显示 `🌐 3 条结果`；没有结果显示 `🌐 无结果`，网络失败显示 `🌐 联网失败` 并回退普通聊天
- 注意：开启后会把你的问题发给所选搜索服务（默认必应；填 API 则发给对应服务商），API Key 只保存在本机；联网结果可能不准确，以来源链接为准

## 怎么用

```bash
# 1. 安装 APK 后选模型（内置直接下，或 adb push 到 /sdcard/WearLlama/ 后点扫描）

# 2. 可选：建知识库
adb push 我的笔记.md /sdcard/WearLlama/知识库/
# → 模型选择页点「重建知识库索引」→ 打开「知识库问答：开」

# 3. 选模型进聊天页，语音或打字发送
```

## 可调参数

| 设置 | 可选项 |
|---|---|
| 上下文长度 | 1024 / 2048 / 4096 / 8192 / 16384 tokens |
| 线程数 | 自动 / 2 / 3 / 4 / 6 / 8 |
| 回复长度 | 256 / 512 / 1024 / 2048 / 4096 |
| 温度 | 0.1 / 0.3 / 0.5 / 0.7 / 0.9 / 1.2 |
| Top-p | 0.5 / 0.7 / 0.85 / 0.95 / 1.0 |
| 重复惩罚 | 1.0 / 1.05 / 1.1 / 1.15 / 1.2 |
| 记忆轮数 | 2 / 4 / 6 / 8 / 12 / 不限 |
| 深度思考 | 开 / 关 |
| 系统提示词 | 任意文本 |

## 已知限制

- 1B 级小模型能力有限（推理、长文理解、开放评价都弱），建议配合知识库/系统提示词；想聪明一点优先 Gemma 3 1B 或更大模型
- 纯 CPU 推理，速度取决于手表 SoC 和线程数
- 2GB 手表建议上下文 2048~4096，8192 以上容易 OOM
- 知识库只支持 UTF-8 `.txt` / `.md`；PDF/Word/图片需先转文字
- 知识库单文件 ≤1.5MB、最多 1500 段，超出会被忽略
- 联网搜索依赖手表网络和第三方搜索服务，失败时自动回退普通聊天；开启后问题会发送给搜索服务商
- 个人 POC，不是成熟商业产品

## 测试

```bash
./gradlew :app:testDebugUnitTest
```

- `KbCoreTest`：中文切块（句末标点、超长句硬切+重叠、丢弃短碎片、换行归一化）、按文件公平配额分配、`index.bin` 头校验与读写回环、余弦检索 top-k 与阈值过滤。核心逻辑在 `KbCore.kt`，为纯 Kotlin，不依赖 Android API。
- `WebSearchParserTest`：必应 RSS / Tavily / Serper / SearXNG 结果解析、HTML 标签/XML 实体清理、结果条数限制、联网 prompt 拼接。

## 构建

环境：Android Studio、Android NDK `27.2.12479018`、CMake `3.22.1`、JDK 17；目标 ABI `armeabi-v7a`（debug 另含 x86_64）。

```bash
git clone https://github.com/bztxdy666/wear.git
cd wear
./gradlew :app:testDebugUnitTest   # JVM 单元测试：切块 / 配额 / index.bin 读写 / 检索
./gradlew :app:assembleDebug
```

GitHub Releases 提供 release 签名的测试包（同时附 `SHA256SUMS.txt` 与 `COMMIT.txt` 记录来源 commit）。

llama.cpp 首次构建时自动拉取最新 master 到 `app/src/main/cpp/llama.cpp`；CI 在 `.github/workflows/build.yml`（Actions 手动触发；填写 `release_tag` 时自动构建签名 release 包并发布 Release，附 `WearLlama-release.apk`、`SHA256SUMS.txt`、`COMMIT.txt`）。

权限：`INTERNET`（下载模型/向量模型）、`MANAGE_EXTERNAL_STORAGE`（读写 `/sdcard/WearLlama`）、`WAKE_LOCK`（防熄屏中断）。

## 致谢

- 原项目 WearLlama：[Ni-co-la-s/WearLlama](https://github.com/Ni-co-la-s/WearLlama)，本项目在其基础上继续开发
- 原生推理层基于 llama.cpp `examples/llama.android/` 示例，扩展了可调 `n_ctx`、chat template `enable_thinking`、embedding JNI
- Wear OS 界面/模型下载器/模型选择器最初借助 codex 编写
- Gemmeh 模型：[Ni-co-la-s/gemmeh](https://github.com/Ni-co-la-s/gemmeh)
- 本地知识库（RAG）与后续内存/稳定性修复由本项目补充

## License

[MIT](LICENSE) © 2026 bztxdy666 · 基于 [Ni-co-la-s/WearLlama](https://github.com/Ni-co-la-s/WearLlama) 修改
