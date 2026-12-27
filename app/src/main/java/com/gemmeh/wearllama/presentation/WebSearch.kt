package com.gemmeh.wearllama.presentation

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

data class WebResult(
    val title: String,
    val snippet: String,
    val url: String,
)

/** 解析必应 RSS 搜索结果的纯 Kotlin 逻辑（可单测） */
object WebSearchParser {
    private val itemRegex = Regex("<item>(.*?)</item>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val titleRegex = Regex("<title>(.*?)</title>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val linkRegex = Regex("<link>(.*?)</link>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val descRegex = Regex("<description>(.*?)</description>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))

    fun parseBingRss(xml: String, maxResults: Int = 3): List<WebResult> {
        if (xml.isBlank() || maxResults <= 0) return emptyList()
        val results = ArrayList<WebResult>()
        for (m in itemRegex.findAll(xml)) {
            if (results.size >= maxResults) break
            val item = m.groupValues[1]
            val title = clean(titleRegex.find(item)?.groupValues?.get(1).orEmpty())
            val link = clean(linkRegex.find(item)?.groupValues?.get(1).orEmpty())
            val desc = clean(descRegex.find(item)?.groupValues?.get(1).orEmpty())
            if (title.isEmpty() && desc.isEmpty()) continue
            results.add(
                WebResult(
                    title = title.take(120),
                    snippet = desc.take(240),
                    url = link,
                )
            )
        }
        return results
    }

    private fun clean(raw: String): String {
        val noCdata = raw.trim()
            .removePrefix("<![CDATA[")
            .removeSuffix("]]>")
        return unescapeXml(noCdata)
            .replace(Regex("<[^>]+>"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    internal fun unescapeXml(s: String): String {
        var out = s
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&#39;", "'")
        out = Regex("&#x([0-9a-fA-F]+);").replace(out) { m ->
            m.groupValues[1].toIntOrNull(16)?.let { String(Character.toChars(it)) } ?: m.value
        }
        out = Regex("&#(\\d+);").replace(out) { m ->
            m.groupValues[1].toIntOrNull()?.let { String(Character.toChars(it)) } ?: m.value
        }
        return out.replace("&amp;", "&")
    }
}

/** 联网搜索：免 key，走 cn.bing.com 的 RSS 结果（标题 + 摘要 + 链接） */
class WebSearch {

    private val client = OkHttpClient.Builder()
        .connectTimeout(8, TimeUnit.SECONDS)
        .readTimeout(8, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.SECONDS)
        .build()

    suspend fun search(query: String, maxResults: Int = 3): List<WebResult> = withContext(Dispatchers.IO) {
        val q = query.trim().take(120)
        if (q.isEmpty()) return@withContext emptyList()
        val url = "https://cn.bing.com/search?format=rss&setlang=zh-Hans&q=" + URLEncoder.encode(q, "UTF-8")
        val request = Request.Builder()
            .url(url)
            .header(
                "User-Agent",
                "Mozilla/5.0 (Linux; Android 14; Wear OS) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36",
            )
            .build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code}")
            val body = response.body?.string() ?: return@withContext emptyList()
            WebSearchParser.parseBingRss(body, maxResults)
        }
    }

    companion object {
        fun buildPrompt(question: String, results: List<WebResult>): String {
            val sb = StringBuilder()
            sb.append("【联网搜索结果】\n")
            results.forEachIndexed { i, r ->
                sb.append('[').append(i + 1).append("] ")
                if (r.title.isNotBlank()) sb.append(r.title).append('\n')
                if (r.snippet.isNotBlank()) sb.append(r.snippet).append('\n')
                if (r.url.isNotBlank()) sb.append(r.url).append('\n')
            }
            sb.append("【回答要求】结合以上搜索结果和你的思考回答用户问题；引用搜索结果时用 [1][2] 标注；搜索结果没有覆盖的内容要明确说明，不要编造来源；用简体中文回答。\n")
            sb.append("问题：").append(question)
            return sb.toString()
        }
    }
}
