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

data class KbDoc(
    val name: String,
    val text: String,
)

class KnowledgeBase(private val context: Context) {

    private val client = OkHttpClient()
    private var chunks: List<KbChunk> = emptyList()
    private var loaded = false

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
        private const val VERSION = 1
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

    fun hasIndex(): Boolean = chunks.isNotEmpty()

    fun chunkCount(): Int = chunks.size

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

    /** 把 index.bin 读进内存；已读过则直接返回是否有索引 */
    fun loadIndex(): Boolean {
        if (loaded) return chunks.isNotEmpty()
        loaded = true
        if (readMeta() == null) {
            chunks = emptyList()
            return false
        }
        return try {
            DataInputStream(BufferedInputStream(indexFile().inputStream())).use { inp ->
                inp.readInt() // magic
                inp.readInt() // version
                inp.readInt() // dim
                inp.readInt() // fileCount
                val count = inp.readInt()
                val list = ArrayList<KbChunk>(count)
                repeat(count) {
                    val source = inp.readUTF()
                    val text = inp.readUTF()
                    val dim = inp.readInt()
                    val vec = FloatArray(dim) { inp.readFloat() }
                    list.add(KbChunk(source, text, vec))
                }
                chunks = list
            }
            chunks.isNotEmpty()
        } catch (_: Throwable) {
            chunks = emptyList()
            false
        }
    }

    /**
     * 全量重建索引：扫描文档 -> 切块 -> 逐块取向量 -> 写 index.bin。
     * @param embed 由 InferenceEngine.embed 提供（返回 L2 归一化向量）
     */
    suspend fun rebuild(
        embed: suspend (String) -> FloatArray?,
        onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    ): KbMeta = withContext(Dispatchers.IO) {
        val docs = readDocs()

        // 先切块，得到总块数，方便报进度
        val pairs = ArrayList<Pair<String, String>>()
        for (doc in docs) {
            if (pairs.size >= MAX_CHUNKS) break
            for (piece in chunkText(doc.text)) {
                if (pairs.size >= MAX_CHUNKS) break
                pairs.add(doc.name to piece)
            }
        }

        if (pairs.isEmpty()) {
            chunks = emptyList()
            loaded = true
            indexFile().delete()
            return@withContext KbMeta(fileCount = docs.size, chunkCount = 0, dim = EMBED_DIM)
        }

        val newChunks = ArrayList<KbChunk>(pairs.size)
        pairs.forEachIndexed { index, (source, text) ->
            val vec = embed(text) ?: error("向量模型不可用")
            newChunks.add(KbChunk(source = source, text = text, vector = vec))
            onProgress(index + 1, pairs.size)
        }

        writeIndex(fileCount = docs.size, list = newChunks)
        chunks = newChunks
        loaded = true
        KbMeta(fileCount = docs.size, chunkCount = newChunks.size, dim = newChunks.first().vector.size)
    }

    /** 问题向量化后按余弦相似度取 top-k，低于阈值的丢掉 */
    suspend fun search(
        question: String,
        embed: suspend (String) -> FloatArray?,
        topK: Int = TOP_K,
        minScore: Float = MIN_SCORE,
    ): List<KbHit> = withContext(Dispatchers.IO) {
        if (!loadIndex()) return@withContext emptyList()
        val q = embed(question) ?: return@withContext emptyList()
        chunks
            .map { c -> KbHit(c, dot(q, c.vector)) }
            .sortedByDescending { it.score }
            .take(topK)
            .filter { it.score >= minScore }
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

    private fun readDocs(): List<KbDoc> =
        listDocs().mapNotNull { f ->
            try {
                if (f.length() > MAX_DOC_BYTES) null
                else KbDoc(f.name, f.readText(Charsets.UTF_8))
            } catch (_: Throwable) {
                null
            }
        }.filter { it.text.isNotBlank() }

    private fun writeIndex(fileCount: Int, list: List<KbChunk>) {
        val target = indexFile()
        val tmp = File(target.absolutePath + ".tmp")
        DataOutputStream(BufferedOutputStream(tmp.outputStream())).use { out ->
            out.writeInt(MAGIC)
            out.writeInt(VERSION)
            out.writeInt(EMBED_DIM)
            out.writeInt(fileCount)
            out.writeInt(list.size)
            for (c in list) {
                out.writeUTF(c.source)
                out.writeUTF(c.text)
                out.writeInt(c.vector.size)
                for (v in c.vector) out.writeFloat(v)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) error("无法写入索引文件")
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        val n = minOf(a.size, b.size)
        var sum = 0f
        for (i in 0 until n) sum += a[i] * b[i]
        return sum
    }
}