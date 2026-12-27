package com.gemmeh.wearllama.presentation

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

class KbCoreTest {

    @get:Rule
    val tmp = TemporaryFolder()

    private fun vector(vararg values: Pair<Int, Float>): FloatArray =
        FloatArray(KbCore.EMBED_DIM).also { v -> values.forEach { (i, x) -> v[i] = x } }

    // ---------------- chunkText ----------------

    @Test
    fun chunkText_emptyOrBlank_returnsEmpty() {
        assertTrue(KbCore.chunkText("").isEmpty())
        assertTrue(KbCore.chunkText("   \n\t  ").isEmpty())
    }

    @Test
    fun chunkText_dropsFragmentsShorterThan8NonWhitespaceChars() {
        assertTrue(KbCore.chunkText("短句。\n你好。\n", maxChars = 240, overlapChars = 40).isEmpty())
        val chunks = KbCore.chunkText("这是一个足够长的完整句子。", maxChars = 240, overlapChars = 40)
        assertEquals(1, chunks.size)
        assertEquals("这是一个足够长的完整句子。", chunks[0])
    }

    @Test
    fun chunkText_splitsByPunctuationAndRespectsMaxChars() {
        val text = (1..30).joinToString("") { "这是第${it}句测试内容，用来验证切块逻辑。" }
        val chunks = KbCore.chunkText(text, maxChars = 60, overlapChars = 10)
        assertTrue(chunks.isNotEmpty())
        for (chunk in chunks) {
            assertTrue("chunk too long: ${chunk.length}", chunk.length <= 60)
            assertTrue(chunk.count { !it.isWhitespace() } >= 8)
        }
    }

    @Test
    fun chunkText_longSentenceHardSplitWithOverlap() {
        val sentence = "一二三四五六七八九十".repeat(10) // 100 chars, no punctuation
        val chunks = KbCore.chunkText(sentence, maxChars = 50, overlapChars = 10)
        assertEquals(3, chunks.size)
        assertEquals(sentence.take(50), chunks[0])
        assertTrue(chunks[1].startsWith(chunks[0].takeLast(10)))
        assertTrue(chunks[2].startsWith(chunks[1].takeLast(10)))
        for (chunk in chunks) assertTrue(chunk.length <= 50)
    }

    @Test
    fun chunkText_normalizesCrLfAndCarriageReturn() {
        val text = "第一句内容足够长。\r\n第二句内容也足够长。\r第三句内容还是足够长。"
        val chunks = KbCore.chunkText(text)
        assertEquals(1, chunks.size)
        assertFalse(chunks[0].contains('\r'))
        assertTrue(chunks[0].contains("第一句"))
        assertTrue(chunks[0].contains("第三句"))
    }

    // ---------------- allocateQuota ----------------

    @Test
    fun allocateQuota_preventsOneLargeFileFromEatingAllQuota() {
        val quota = KbCore.allocateQuota(listOf(1000, 2), maxChunks = 100)
        assertEquals(100, quota.sum())
        assertEquals(2, quota[1])
        assertEquals(98, quota[0])
    }

    @Test
    fun allocateQuota_distributesRemainderRoundRobin() {
        val quota = KbCore.allocateQuota(listOf(1000, 1000, 1000), maxChunks = 10)
        assertEquals(10, quota.sum())
        assertArrayEquals(intArrayOf(4, 3, 3), quota)
    }

    @Test
    fun allocateQuota_doesNotExceedAvailableChunks() {
        val quota = KbCore.allocateQuota(listOf(2, 2), maxChunks = 100)
        assertArrayEquals(intArrayOf(2, 2), quota)
        assertTrue(KbCore.allocateQuota(emptyList(), 100).isEmpty())
    }

    // ---------------- index.bin read/write ----------------

    @Test
    fun indexWriteReadRoundTrip() {
        val file = tmp.newFile("index.bin")
        val v1 = vector(0 to 1f)
        val v2 = vector(0 to 0.6f, 1 to 0.8f)
        val chunks = listOf(
            KbChunk("使用笔记.md", "咖啡店 wifi 密码是 8848coffee。", v1),
            KbChunk("员工手册.txt", "星野咖啡店位于测试路 1 号。", v2),
        )
        DataOutputStream(file.outputStream().buffered()).use { out ->
            KbCore.writeHeader(out, KbCore.EMBED_DIM, fileCount = 2, chunkCount = chunks.size)
            chunks.forEach { KbCore.writeChunk(out, it) }
        }

        val meta = DataInputStream(file.inputStream().buffered()).use { KbCore.readMeta(it) }
        assertNotNull(meta)
        assertEquals(KbMeta(fileCount = 2, chunkCount = 2, dim = KbCore.EMBED_DIM), meta)

        val read = DataInputStream(file.inputStream().buffered()).use { KbCore.readAll(it) }
        assertEquals(2, read.size)
        assertEquals("使用笔记.md", read[0].source)
        assertEquals("咖啡店 wifi 密码是 8848coffee。", read[0].text)
        assertArrayEquals(v1, read[0].vector, 0.0001f)
        assertEquals("员工手册.txt", read[1].source)
        assertArrayEquals(v2, read[1].vector, 0.0001f)
    }

    @Test
    fun readMeta_rejectsBadVersionOrDim() {
        val badVersion = ByteArrayOutputStream().also { bos ->
            DataOutputStream(bos).use { out ->
                out.writeInt(KbCore.MAGIC)
                out.writeInt(KbCore.VERSION + 1)
                out.writeInt(KbCore.EMBED_DIM)
                out.writeInt(1)
                out.writeInt(1)
            }
        }.toByteArray()
        assertNull(KbCore.readMeta(DataInputStream(ByteArrayInputStream(badVersion))))

        val badDim = ByteArrayOutputStream().also { bos ->
            DataOutputStream(bos).use { out ->
                KbCore.writeHeader(out, dim = 128, fileCount = 1, chunkCount = 1)
            }
        }.toByteArray()
        assertNull(KbCore.readMeta(DataInputStream(ByteArrayInputStream(badDim))))

        val noChunks = ByteArrayOutputStream().also { bos ->
            DataOutputStream(bos).use { out ->
                KbCore.writeHeader(out, KbCore.EMBED_DIM, fileCount = 0, chunkCount = 0)
            }
        }.toByteArray()
        assertNull(KbCore.readMeta(DataInputStream(ByteArrayInputStream(noChunks))))
    }

    @Test
    fun search_returnsTopKAboveThresholdInDescendingOrder() {
        val file = tmp.newFile("search.bin")
        val chunks = listOf(
            KbChunk("a.md", "低相关", vector(0 to 0.2f, 1 to 0.98f)),
            KbChunk("b.md", "最相关", vector(0 to 1f)),
            KbChunk("c.md", "次相关", vector(0 to 0.7f, 1 to 0.71f)),
        )
        DataOutputStream(file.outputStream().buffered()).use { out ->
            KbCore.writeHeader(out, KbCore.EMBED_DIM, fileCount = 3, chunkCount = chunks.size)
            chunks.forEach { KbCore.writeChunk(out, it) }
        }
        val hits = KbCore.search(file, vector(0 to 1f), topK = 2, minScore = 0.35f)
        assertEquals(2, hits.size)
        assertEquals("b.md", hits[0].chunk.source)
        assertEquals("c.md", hits[1].chunk.source)
        assertTrue(hits[0].score > hits[1].score)

        val none = KbCore.search(file, vector(0 to -1f), topK = 3, minScore = 0.35f)
        assertTrue(none.isEmpty())
    }

    @Test
    fun search_badHeader_returnsEmpty() {
        val file = tmp.newFile("bad.bin")
        DataOutputStream(file.outputStream().buffered()).use { out ->
            out.writeInt(0x12345678)
            out.writeInt(KbCore.VERSION)
            out.writeInt(KbCore.EMBED_DIM)
            out.writeInt(1)
            out.writeInt(1)
        }
        assertTrue(KbCore.search(file, vector(0 to 1f)).isEmpty())
    }
}
