package com.gemmeh.wearllama.presentation

import android.content.Context
import android.os.PowerManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

/**
 * 本地知识库（RAG）的纯逻辑层：
 *  文档扫描 -> 切块 -> 调 embedding（bge-small-zh-v1.5，llama.cpp 原生）-> 存 index.bin
 *  提问时：问题向量化 -> 余弦 top-k -> 拼成 prompt
 *
 * 文档来源（用户自己填）：
 *  1. /sdcard/WearLlama/知识库/ （App 启动时自动新建，adb push / 文件管理器直接丢）
 *  2. filesDir/kb/             （App 内部目录，兼容旧路径 /sdcard/WearLlama/kb/）
 *  支持的扩展名：txt / md / markdown / text，UTF-8 编码，单个文件 <= 1.5MB。
 */
data class KbChunk(
    val source: String,
    val text: String,
    val vector: FloatArray,
)

data class KbHit(
    val chunk: KbChunk,
    val score: Float,
)

data class KbMeta(
    val fileCount: Int,
    val chunkCount: Int,
    val dim: Int,
)

class KnowledgeBase(private val context: Context) {

    private val client = OkHttpClient()

    companion object {
        const val EMBED_MODEL_FILE = "bge-small-zh-v1.5-q8_0.gguf"

        /** 下载源：优先国内可访问的 hf-mirror，失败再回退官方 huggingface */
        val EMBED_MODEL_URLS = listOf(
            "https://hf-mirror.com/CompendiumLabs/bge-small-zh-v1.5-gguf/resolve/main/bge-small-zh-v1.5-q8_0.gguf",
            "https://huggingface.co/CompendiumLabs/bge-small-zh-v1.5-gguf/resolve/main/bge-small-zh-v1.5-q8_0.gguf",
        )
        const val EMBED_DIM = 512

        /** 每块最大字符数（中文约 1 字 ≈ 1 token，留足余量给 bge 的 512 token 上限） */
        const val CHUNK_CHARS = 240
        const val OVERLAP_CHARS = 40

        const val TOP_K = 3
        const val MIN_SCORE = 0.35f

        /** 手表内存有限：最多索引的块数 & 单文件大小 */
        const val MAX_CHUNKS = 1500
        const val MAX_DOC_BYTES = 1_500_000L

        /** 外部知识库目录：App 启动时自动新建，用户把 .txt/.md 丢进去即可 */
        const val EXTERNAL_KB_DIR = "/sdcard/WearLlama/知识库"

        /** 旧路径，保留兼容：存在的话也一起扫 */
        private const val LEGACY_KB_DIR = "/sdcard/WearLlama/kb"

        private const val MAGIC = 0x4B423031 // "KB01"

        /** v2：流式索引（不整体读入内存）；切块规则/布局变化都要递增版本让旧索引失效 */
        private const val VERSION = 2
        private val DOC_EXTENSIONS = setOf("txt", "md", "markdown", "text")
    }

    fun externalKbDir(): File = File(EXTERNAL_KB_DIR).also { if (!it.exists()) it.mkdirs() }

    private fun internalKbDir(): File = File(context.filesDir, "kb").also { if (!it.exists()) it.mkdirs() }

    private fun indexFile(): File = File(internalKbDir(), "index.bin")

    fun embeddingModelFile(): File =
        File(File(context.filesDir, "embed").also { it.mkdirs() }, EMBED_MODEL_FILE)

    /** 待索引的文档列表（外部「知识库」目录 + 内部目录 + 旧 kb 目录） */
    fun listDocs(): List<File> {
        val legacy = File(LEGACY_KB_DIR).takeIf { it.isDirectory }
        val dirs = listOfNotNull(externalKbDir(), internalKbDir(), legacy)
        return dirs
            .flatMap { dir -> dir.listFiles().orEmpty().asList() }
            .filter { it.isFile && it.extension.lowercase() in DOC_EXTENSIONS && it.length() > 0L }
            .distinctBy { it.absolutePath }
            .sortedBy { it.name }
    }

    fun hasIndex(): Boolean = readMeta() != null

    /** 只读索引头，用于启动时显示"已索引 N 文件 / M 段" */
    fun readMeta(): KbMeta? {
        val f = indexFile()
        if (!f.exists() || f.length() < 20L) return null
        return try {
            DataInputStream(BufferedInputStream(f.inputStream())).use { inp ->
                val magic = inp.readInt()
                val version = inp.readInt()
                val dim = inp.readInt()
                val files = inp.readInt()
                val count = inp.readInt()
                if (magic != MAGIC || version != VERSION || dim != EMBED_DIM || count <= 0) null
                else KbMeta(fileCount = files, chunkCount = count, dim = dim)
            }
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * 全量重建索引（流式，内存占用与文档总大小无关）：
     *  第一遍只数总块数（读完一个文件就丢）→ 第二遍逐个文件切块、逐块取向量、直接写临时文件
     *  → 最后拼上文件头 rename 成 index.bin。整个过程最多只持有一个文件的文本 + 一个块 + 一个向量。
     * @param embed 由 InferenceEngine.embed 提供（返回 L2 归一化向量）
     */
    suspend fun rebuild(
        embed: suspend (String) -> FloatArray?,
        onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    ): KbMeta = withContext(Dispatchers.IO) {
        val docs = listDocs()
        if (docs.isEmpty()) {
            indexFile().delete()
            return@withContext KbMeta(fileCount = 0, chunkCount = 0, dim = EMBED_DIM)
        }

        // 第一遍：只数每个文件的块数，不保留任何文本
        val entries = ArrayList<Pair<File, Int>>()
        for (f in docs) {
            val text = readDocText(f) ?: continue
            val n = chunkText(text).size
            if (n > 0) entries.add(f to n)
        }
        if (entries.isEmpty()) {
            indexFile().delete()
            return@withContext KbMeta(fileCount = docs.size, chunkCount = 0, dim = EMBED_DIM)
        }

        // 按文件公平分配 MAX_CHUNKS 配额：先给每个文件保底，剩余额度再按顺序补给，
        // 避免排在前面的一个大文件把 1500 段全吃光、其它文件一个都索引不到
        val quota = IntArray(entries.size)
        var remaining = MAX_CHUNKS
        val base = maxOf(1, MAX_CHUNKS / entries.size)
        for (i in entries.indices) {
            val take = minOf(entries[i].second, base, remaining)
            quota[i] = take
            remaining -= take
        }
        var progressed = true
        while (remaining > 0 && progressed) {
            progressed = false
            for (i in entries.indices) {
                if (remaining <= 0) break
                if (quota[i] < entries[i].second) {
                    quota[i]++
                    remaining--
                    progressed = true
                }
            }
        }
        val total = quota.sum()
        if (total <= 0) {
            indexFile().delete()
            return@withContext KbMeta(fileCount = docs.size, chunkCount = 0, dim = EMBED_DIM)
        }

        val target = indexFile()
        val body = File(target.absolutePath + ".body")
        val tmp = File(target.absolutePath + ".tmp")
        body.delete()
        tmp.delete()
        var done = 0
        var filesIndexed = 0
        try {
            DataOutputStream(BufferedOutputStream(body.outputStream())).use { out ->
                loop@ for (i in entries.indices) {
                    if (done >= total) break
                    val limit = quota[i]
                    if (limit <= 0) continue
                    val f = entries[i].first
                    val text = readDocText(f) ?: continue
                    var taken = 0
                    for (piece in chunkText(text)) {
                        if (taken >= limit || done >= total) break
                        val vec = embed(piece) ?: error("向量模型不可用")
                        out.writeUTF(f.name)
                        out.writeUTF(piece)
                        out.writeInt(vec.size)
                        for (v in vec) out.writeFloat(v)
                        done++
                        taken++
                        onProgress(done, total)
                    }
                    if (taken > 0) filesIndexed++
                }
                out.flush()
            }
            if (done == 0) {
                indexFile().delete()
                return@withContext KbMeta(fileCount = docs.size, chunkCount = 0, dim = EMBED_DIM)
            }
            // 写最终索引：文件头 + body 原样拷贝（流式拷贝，不占内存）
            DataOutputStream(BufferedOutputStream(tmp.outputStream())).use { out ->
                out.writeInt(MAGIC)
                out.writeInt(VERSION)
                out.writeInt(EMBED_DIM)
                out.writeInt(filesIndexed)
                out.writeInt(done)
                out.flush()
                body.inputStream().use { input ->
                    val buf = ByteArray(DEFAULT_BUFFER_SIZE)
                    while (true) {
                        val r = input.read(buf)
                        if (r < 0) break
                        out.write(buf, 0, r)
                    }
                }
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) error("无法写入索引文件")
            KbMeta(fileCount = filesIndexed, chunkCount = done, dim = EMBED_DIM)
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        } finally {
            body.delete()
        }
    }

    /** 问题向量化后按余弦相似度取 top-k，低于阈值的丢掉；顺序扫描 index.bin，不把整库读进内存 */
    suspend fun search(
        question: String,
        embed: suspend (String) -> FloatArray?,
        topK: Int = TOP_K,
        minScore: Float = MIN_SCORE,
    ): List<KbHit> = withContext(Dispatchers.IO) {
        if (readMeta() == null) return@withContext emptyList()
        val q = embed(question) ?: return@withContext emptyList()
        val hits = ArrayList<KbHit>(topK + 1)
        var vec = FloatArray(EMBED_DIM)
        try {
            DataInputStream(BufferedInputStream(indexFile().inputStream())).use { inp ->
                inp.readInt() // magic
                inp.readInt() // version
                inp.readInt() // dim
                inp.readInt() // fileCount
                val count = inp.readInt()
                for (i in 0 until count) {
                    val source = inp.readUTF()
                    val text = inp.readUTF()
                    val dim = inp.readInt()
                    if (vec.size != dim) vec = FloatArray(dim)
                    for (j in 0 until dim) vec[j] = inp.readFloat()
                    val score = dot(q, vec)
                    if (score >= minScore) {
                        val candidate = KbHit(KbChunk(source, text, FloatArray(0)), score)
                        // 维护 topK 有序小列表（topK 很小，直接插入）
                        var pos = hits.size
                        while (pos > 0 && hits[pos - 1].score < score) pos--
                        hits.add(pos, candidate)
                        if (hits.size > topK) hits.removeAt(hits.size - 1)
                    }
                }
            }
        } catch (_: Throwable) {
            return@withContext emptyList()
        }
        hits
    }

    /** 把检索结果拼成给 1B 模型看的 prompt（资料在前、问题在后，规则要短） */
    fun buildPrompt(question: String, hits: List<KbHit>): String {
        val sb = StringBuilder()
        sb.append("【知识库资料】\n")
        hits.forEachIndexed { i, h ->
            sb.append('[').append(i + 1).append("] ")
                .append(h.chunk.text.trim()).append('\n')
        }
        sb.append("【回答要求】只根据上面资料回答；资料里没有的内容就回答“知识库里没有相关内容”；不要编造；用简体中文回答。\n")
        sb.append("问题：").append(question)
        return sb.toString()
    }

    /**
     * 准备 embedding 模型（约 25MB，bge-small-zh-v1.5-q8_0.gguf）到 filesDir/embed/：
     *  1. 已存在 → 直接用
     *  2. 用户手动推到 /sdcard/WearLlama/ 或 /sdcard/WearLlama/知识库/ 的 → 直接拷进来
     *  3. 都没有 → 联网下载：先 hf-mirror.com（国内可访问），失败再回退 huggingface.co
     */
    suspend fun ensureEmbeddingModel(onProgress: (Int) -> Unit = {}): File = withContext(Dispatchers.IO) {
        val target = embeddingModelFile()
        if (target.exists() && target.length() > 1_000_000L) {
            onProgress(100)
            return@withContext target
        }

        // 2) 外部手动放入的模型文件：拷到 filesDir/embed/
        val external = externalEmbeddingCandidates().firstOrNull { it.exists() && it.length() > 1_000_000L }
        if (external != null) {
            val tmp = File(target.absolutePath + ".copy")
            try {
                external.inputStream().use { input -> tmp.outputStream().use { output -> input.copyTo(output) } }
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) throw IllegalStateException("Failed to copy embedding model")
                onProgress(100)
                return@withContext target
            } catch (t: Throwable) {
                tmp.delete()
                throw t
            }
        }

        // 3) 联网下载：多个源依次尝试
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WearLlama:EmbedDownloadWakeLock")
        try {
            wakeLock.acquire(30 * 60 * 1000L)
            var lastError: Throwable? = null
            for (url in EMBED_MODEL_URLS) {
                val part = File(target.absolutePath + ".part")
                try {
                    downloadEmbeddingModel(url, part, onProgress)
                    if (part.length() <= 0L) throw IllegalStateException("Empty embedding model")
                    if (target.exists()) target.delete()
                    if (!part.renameTo(target)) throw IllegalStateException("Failed to finalize embedding model")
                    onProgress(100)
                    return@withContext target
                } catch (t: Throwable) {
                    part.delete()
                    lastError = t
                }
            }
            throw lastError ?: IllegalStateException("下载向量模型失败")
        } finally {
            if (wakeLock.isHeld) wakeLock.release()
        }
    }

    /** 用户手动推到外部的向量模型候选位置：/sdcard/WearLlama/ 或 /sdcard/WearLlama/知识库/ */
    private fun externalEmbeddingCandidates(): List<File> = listOfNotNull(
        File(EXTERNAL_KB_DIR).parentFile?.let { File(it, EMBED_MODEL_FILE) },
        File(EXTERNAL_KB_DIR, EMBED_MODEL_FILE),
    )

    private fun downloadEmbeddingModel(url: String, part: File, onProgress: (Int) -> Unit) {
        val request = Request.Builder().url(url).build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code} @ $url")
            val body = response.body ?: throw IllegalStateException("Empty response body")
            val total = body.contentLength().takeIf { it > 0L }
            var done = 0L
            var lastEmitAt = 0L
            body.byteStream().use { input ->
                part.outputStream().use { output ->
                    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                    while (true) {
                        val read = input.read(buffer)
                        if (read < 0) break
                        output.write(buffer, 0, read)
                        done += read
                        if (total != null) {
                            val now = System.currentTimeMillis()
                            if (now - lastEmitAt >= 200L) {
                                onProgress(((done * 100L) / total).toInt().coerceIn(0, 99))
                                lastEmitAt = now
                            }
                        }
                    }
                    output.flush()
                }
            }
        }
    }

    /**
     * 中文切块：
     *  - 按句号/问号/叹号/分号/换行分句，不切断句子
     *  - 相邻句子拼到 <= maxChars；换块时把上一块末尾 overlapChars 作为重叠
     *  - 单句超长则按 maxChars 硬切（带重叠）
     *  - 丢弃不足 8 个非空白字符的碎片
     */
    internal fun chunkText(
        text: String,
        maxChars: Int = CHUNK_CHARS,
        overlapChars: Int = OVERLAP_CHARS,
    ): List<String> {
        val normalized = text.replace("\r\n", "\n").replace('\r', '\n').trim()
        if (normalized.isEmpty()) return emptyList()

        val sentences = ArrayList<String>()
        val buf = StringBuilder()
        for (ch in normalized) {
            buf.append(ch)
            if (ch == '。' || ch == '！' || ch == '？' || ch == '；' ||
                ch == '!' || ch == '?' || ch == ';' || ch == '\n'
            ) {
                val s = buf.toString().trim()
                if (s.isNotEmpty()) sentences.add(s)
                buf.setLength(0)
            }
        }
        if (buf.isNotBlank()) sentences.add(buf.toString().trim())

        val result = ArrayList<String>()
        var current = StringBuilder()

        fun flush() {
            val s = current.toString().trim()
            if (s.count { !it.isWhitespace() } >= 8) result.add(s)
            current = StringBuilder()
        }

        for (sentence in sentences) {
            if (sentence.length > maxChars) {
                if (current.isNotEmpty()) flush()
                var start = 0
                while (start < sentence.length) {
                    val end = minOf(start + maxChars, sentence.length)
                    val piece = sentence.substring(start, end).trim()
                    if (piece.count { !it.isWhitespace() } >= 8) result.add(piece)
                    if (end >= sentence.length) break
                    start = (end - overlapChars).coerceAtLeast(start + 1)
                }
                continue
            }
            if (current.length + sentence.length > maxChars && current.isNotEmpty()) {
                val prev = current.toString()
                flush()
                val tail = prev.takeLast(minOf(overlapChars, prev.length)).trimStart()
                if (tail.isNotEmpty()) current.append(tail)
            }
            current.append(sentence)
        }
        if (current.isNotBlank()) flush()
        return result
    }

    /** 读取单个文档文本；超限 / 读失败返回 null（调用方用完即丢，不再把全部文档堆在内存） */
    private fun readDocText(f: File): String? =
        try {
            if (f.length() > MAX_DOC_BYTES) null
            else f.readText(Charsets.UTF_8).takeIf { it.isNotBlank() }
        } catch (_: Throwable) {
            null
        }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        val n = minOf(a.size, b.size)
        var sum = 0f
        for (i in 0 until n) sum += a[i] * b[i]
        return sum
    }
}