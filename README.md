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
