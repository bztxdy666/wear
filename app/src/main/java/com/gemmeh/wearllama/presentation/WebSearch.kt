package com.gemmeh.wearllama.presentation

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

data class WebResult(
    val title: String,
    val snippet: String,
    val url: String,
)

data class WebSearchConfig(
    val provider: String = "bing",
    val apiKey: String = "",
    val apiUrl: String = "",
)

/** 解析搜索结果 JSON / RSS 的纯 Kotlin 逻辑（可单测） */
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

    /** Tavily: {"results":[{"title":"","url":"","content":""}]} */
    fun parseTavily(json: String, maxResults: Int = 3): List<WebResult> {
        if (json.isBlank() || maxResults <= 0) return emptyList()
        return try {
            val arr = JSONObject(json).optJSONArray("results") ?: return emptyList()
            val out = ArrayList<WebResult>()
            for (i in 0 until arr.length()) {
                if (out.size >= maxResults) break
                val o = arr.optJSONObject(i) ?: continue
                out.add(
                    WebResult(
                        title = o.optString("title").take(120),
                        snippet = o.optString("content").replace(Regex("\\s+"), " ").trim().take(240),
                        url = o.optString("url"),
                    )
                )
            }
            out
        } catch (_: Throwable) {
            emptyList()
        }
    }

    /** Serper.dev: {"organic":[{"title":"","link":"","snippet":""}]} */
    fun parseSerper(json: String, maxResults: Int = 3): List<WebResult> {
        if (json.isBlank() || maxResults <= 0) return emptyList()
        return try {
            val arr = JSONObject(json).optJSONArray("organic") ?: return emptyList()
            val out = ArrayList<WebResult>()
            for (i in 0 until arr.length()) {
                if (out.size >= maxResults) break
                val o = arr.optJSONObject(i) ?: continue
                out.add(
                    WebResult(
                        title = o.optString("title").take(120),
                        snippet = o.optString("snippet").replace(Regex("\\s+"), " ").trim().take(240),
                        url = o.optString("link"),
                    )
                )
            }
            out
        } catch (_: Throwable) {
            emptyList()
        }
    }

    /** SearXNG: {"results":[{"title":"","url":"","content":""}]} */
    fun parseSearxng(json: String, maxResults: Int = 3): List<WebResult> {
        if (json.isBlank() || maxResults <= 0) return emptyList()
        return try {
            val arr = JSONObject(json).optJSONArray("results") ?: return emptyList()
            val out = ArrayList<WebResult>()
            for (i in 0 until arr.length()) {
                if (out.size >= maxResults) break
                val o = arr.optJSONObject(i) ?: continue
                out.add(
                    WebResult(
                        title = o.optString("title").take(120),
                        snippet = o.optString("content").replace(Regex("\\s+"), " ").trim().take(240),
                        url = o.optString("url"),
                    )
                )
            }
            out
        } catch (_: Throwable) {
            emptyList()
        }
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

/**
 * 联网搜索：默认必应 RSS（免 key）；也可在设置里填搜索 API：
 *  - Tavily：API Key 必填，POST https://api.tavily.com/search
 *  - Serper：API Key 必填，POST https://google.serper.dev/search
 *  - SearXNG：API 地址（如 https://searx.example.com）必填，GET /search?format=json
 */
class WebSearch {

    private val client = OkHttpClient.Builder()
        .connectTimeout(8, TimeUnit.SECONDS)
        .readTimeout(8, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.SECONDS)
        .build()

    suspend fun search(
        query: String,
        config: WebSearchConfig = WebSearchConfig(),
        maxResults: Int = 3,
    ): List<WebResult> = withContext(Dispatchers.IO) {
        val q = query.trim().take(120)
        if (q.isEmpty()) return@withContext emptyList()
        when (config.provider) {
            "tavily" -> searchTavily(q, config, maxResults)
            "serper" -> searchSerper(q, config, maxResults)
            "searxng" -> searchSearxng(q, config, maxResults)
            else -> searchBingRss(q, maxResults)
        }
    }

    private fun searchBingRss(query: String, maxResults: Int): List<WebResult> {
        val url = "https://cn.bing.com/search?format=rss&setlang=zh-Hans&q=" + URLEncoder.encode(query, "UTF-8")
        val request = Request.Builder().url(url).header("User-Agent", USER_AGENT).build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code}")
            val body = response.body?.string() ?: return emptyList()
            return WebSearchParser.parseBingRss(body, maxResults)
        }
    }

    private fun searchTavily(query: String, config: WebSearchConfig, maxResults: Int): List<WebResult> {
        val key = config.apiKey.trim()
        if (key.isEmpty()) throw IllegalStateException("未配置 API Key")
        val url = config.apiUrl.trim().ifEmpty { "https://api.tavily.com/search" }
        val json = JSONObject()
            .put("api_key", key)
            .put("query", query)
            .put("max_results", maxResults)
            .put("search_depth", "basic")
            .toString()
        val request = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer $key")
            .header("User-Agent", USER_AGENT)
            .post(json.toRequestBody(JSON_MEDIA_TYPE))
            .build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code}")
            val body = response.body?.string() ?: return emptyList()
            return WebSearchParser.parseTavily(body, maxResults)
        }
    }

    private fun searchSerper(query: String, config: WebSearchConfig, maxResults: Int): List<WebResult> {
        val key = config.apiKey.trim()
        if (key.isEmpty()) throw IllegalStateException("未配置 API Key")
        val url = config.apiUrl.trim().ifEmpty { "https://google.serper.dev/search" }
        val json = JSONObject()
            .put("q", query)
            .put("num", maxResults)
            .toString()
        val request = Request.Builder()
            .url(url)
            .header("X-API-KEY", key)
            .header("User-Agent", USER_AGENT)
            .post(json.toRequestBody(JSON_MEDIA_TYPE))
            .build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code}")
            val body = response.body?.string() ?: return emptyList()
            return WebSearchParser.parseSerper(body, maxResults)
        }
    }

    private fun searchSearxng(query: String, config: WebSearchConfig, maxResults: Int): List<WebResult> {
        val base = config.apiUrl.trim().trimEnd('/')
        if (base.isEmpty()) throw IllegalStateException("未配置 API 地址")
        val url = "$base/search?format=json&q=" + URLEncoder.encode(query, "UTF-8")
        val builder = Request.Builder().url(url).header("User-Agent", USER_AGENT)
        if (config.apiKey.isNotBlank()) builder.header("Authorization", "Bearer ${config.apiKey.trim()}")
        client.newCall(builder.build()).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("HTTP ${response.code}")
            val body = response.body?.string() ?: return emptyList()
            return WebSearchParser.parseSearxng(body, maxResults)
        }
    }

    companion object {
        const val PROVIDER_BING = "bing"
        const val PROVIDER_TAVILY = "tavily"
        const val PROVIDER_SERPER = "serper"
        const val PROVIDER_SEARXNG = "searxng"
        const val USER_AGENT = "Mozilla/5.0 (Linux; Android 14; Wear OS) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36"
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        val PROVIDERS = listOf(
            PROVIDER_BING to "必应 RSS",
            PROVIDER_TAVILY to "Tavily",
            PROVIDER_SERPER to "Serper",
            PROVIDER_SEARXNG to "SearXNG",
        )

        fun providerLabel(id: String): String =
            PROVIDERS.firstOrNull { it.first == id }?.second ?: "必应 RSS"

        fun nextProvider(id: String): String {
            val idx = PROVIDERS.indexOfFirst { it.first == id }
            return PROVIDERS[(idx + 1) % PROVIDERS.size].first
        }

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
