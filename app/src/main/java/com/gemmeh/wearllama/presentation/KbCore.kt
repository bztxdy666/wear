package com.gemmeh.wearllama.presentation

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

/**
 * 本地知识库的纯 Kotlin 核心逻辑（不依赖 Android API，可直接跑 JVM 单元测试）：
 * 中文切块、索引配额分配、index.bin 读写、余弦检索。
 */
object KbCore {
    const val EMBED_DIM = 512
    const val CHUNK_CHARS = 240
    const val OVERLAP_CHARS = 40
    const val MAX_CHUNKS = 1500

    const val MAGIC = 0x4B423031 // "KB01"
    const val VERSION = 2

    val DOC_EXTENSIONS = setOf("txt", "md", "markdown", "text")

    /**
     * 中文切块：
     *  - 按句号/问号/叹号/分号/换行分句，不切断句子
     *  - 相邻句子拼到 <= maxChars；换块时把上一块末尾 overlapChars 作为重叠
     *  - 单句超长则按 maxChars 硬切（带重叠）
     *  - 丢弃不足 8 个非空白字符的碎片
     */
    fun chunkText(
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

    /**
     * 按文件公平分配 MAX_CHUNKS 配额：先给每个文件保底，剩余额度再按顺序补给，
     * 避免排在前面的一个大文件把 1500 段全吃光、其它文件一个都索引不到。
     */
    fun allocateQuota(chunkCounts: List<Int>, maxChunks: Int = MAX_CHUNKS): IntArray {
        if (chunkCounts.isEmpty() || maxChunks <= 0) return IntArray(chunkCounts.size)
        val quota = IntArray(chunkCounts.size)
        var remaining = maxChunks
        val base = maxOf(1, maxChunks / chunkCounts.size)
        for (i in chunkCounts.indices) {
            val take = minOf(chunkCounts[i], base, remaining)
            quota[i] = take
            remaining -= take
        }
        var progressed = true
        while (remaining > 0 && progressed) {
            progressed = false
            for (i in chunkCounts.indices) {
                if (remaining <= 0) break
                if (quota[i] < chunkCounts[i]) {
                    quota[i]++
                    remaining--
                    progressed = true
                }
            }
        }
        return quota
    }

    fun dot(a: FloatArray, b: FloatArray): Float {
        val n = minOf(a.size, b.size)
        var sum = 0f
        for (i in 0 until n) sum += a[i] * b[i]
        return sum
    }

    fun writeHeader(out: DataOutputStream, dim: Int, fileCount: Int, chunkCount: Int) {
        out.writeInt(MAGIC)
        out.writeInt(VERSION)
        out.writeInt(dim)
        out.writeInt(fileCount)
        out.writeInt(chunkCount)
    }

    fun writeChunk(out: DataOutputStream, chunk: KbChunk) {
        out.writeUTF(chunk.source)
        out.writeUTF(chunk.text)
        out.writeInt(chunk.vector.size)
        for (v in chunk.vector) out.writeFloat(v)
    }

    /** 读取索引头；magic/version/dim 不匹配或段数 <= 0 时返回 null */
    fun readMeta(inp: DataInputStream): KbMeta? {
        val magic = inp.readInt()
        val version = inp.readInt()
        val dim = inp.readInt()
        val files = inp.readInt()
        val count = inp.readInt()
        return if (magic != MAGIC || version != VERSION || dim != EMBED_DIM || count <= 0) {
            null
        } else {
            KbMeta(fileCount = files, chunkCount = count, dim = dim)
        }
    }

    /** 读取整个索引（主要给测试和小数据用；手表端检索走 search(File, ...) 顺序扫描） */
    fun readAll(inp: DataInputStream): List<KbChunk> {
        val meta = readMeta(inp) ?: return emptyList()
        val chunks = ArrayList<KbChunk>(meta.chunkCount)
        repeat(meta.chunkCount) {
            val source = inp.readUTF()
            val text = inp.readUTF()
            val dim = inp.readInt()
            val vector = FloatArray(dim)
            for (i in 0 until dim) vector[i] = inp.readFloat()
            chunks.add(KbChunk(source, text, vector))
        }
        return chunks
    }

    /** 顺序扫描索引文件，按余弦相似度取 top-k（低于阈值丢弃） */
    fun search(
        indexFile: File,
        questionVector: FloatArray,
        topK: Int = 3,
        minScore: Float = 0.35f,
    ): List<KbHit> {
        if (topK <= 0) return emptyList()
        val hits = ArrayList<KbHit>(topK + 1)
        var vec = FloatArray(EMBED_DIM)
        DataInputStream(indexFile.inputStream().buffered()).use { inp ->
            val magic = inp.readInt()
            val version = inp.readInt()
            val dim = inp.readInt()
            inp.readInt() // fileCount
            val count = inp.readInt()
            if (magic != MAGIC || version != VERSION || dim != EMBED_DIM || count <= 0) return emptyList()
            for (i in 0 until count) {
                val source = inp.readUTF()
                val text = inp.readUTF()
                val chunkDim = inp.readInt()
                if (vec.size != chunkDim) vec = FloatArray(chunkDim)
                for (j in 0 until chunkDim) vec[j] = inp.readFloat()
                val score = dot(questionVector, vec)
                if (score >= minScore) {
                    val candidate = KbHit(KbChunk(source, text, FloatArray(0)), score)
                    var pos = hits.size
                    while (pos > 0 && hits[pos - 1].score < score) pos--
                    hits.add(pos, candidate)
                    if (hits.size > topK) hits.removeAt(hits.size - 1)
                }
            }
        }
        return hits
    }
}