package com.gemmeh.wearllama.presentation

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class WebSearchParserTest {

    private val sampleRss = """
        <?xml version="1.0" encoding="utf-8" ?>
        <rss version="2.0"><channel>
          <title>必应：测试</title>
          <item>
            <title>星野咖啡店 &amp; 员工手册</title>
            <link>https://example.com/a</link>
            <description>&lt;b&gt;星野咖啡店&lt;/b&gt; wifi 密码是 &quot;8848coffee&quot;。</description>
          </item>
          <item>
            <title><![CDATA[第二篇 <i>标题</i>]]></title>
            <link>https://example.com/b</link>
            <description>第二段摘要 &#39;这里有&#x4e2d;&#25991;&#39; 测试</description>
          </item>
          <item>
            <title>第三篇</title>
            <link>https://example.com/c</link>
            <description>第三段摘要</description>
          </item>
        </channel></rss>
    """.trimIndent()

    @Test
    fun parseBingRss_parsesAndCleansItems() {
        val results = WebSearchParser.parseBingRss(sampleRss, maxResults = 3)
        assertEquals(3, results.size)
        assertEquals("星野咖啡店 & 员工手册", results[0].title)
        assertEquals("https://example.com/a", results[0].url)
        assertEquals("星野咖啡店 wifi 密码是 \"8848coffee\"。", results[0].snippet)
        assertEquals("第二篇 标题", results[1].title)
        assertEquals("第二段摘要 '这里有中文' 测试", results[1].snippet)
    }

    @Test
    fun parseBingRss_respectsMaxResults() {
        assertEquals(2, WebSearchParser.parseBingRss(sampleRss, maxResults = 2).size)
        assertEquals(0, WebSearchParser.parseBingRss(sampleRss, maxResults = 0).size)
    }

    @Test
    fun parseBingRss_badOrEmptyXmlReturnsEmpty() {
        assertTrue(WebSearchParser.parseBingRss("").isEmpty())
        assertTrue(WebSearchParser.parseBingRss("<html>no items</html>").isEmpty())
    }

    @Test
    fun buildPrompt_containsResultsAndRules() {
        val prompt = WebSearch.buildPrompt(
            "咖啡店 wifi 密码是什么",
            listOf(WebResult("星野咖啡店", "wifi 密码 8848coffee", "https://example.com/a")),
        )
        assertTrue(prompt.contains("【联网搜索结果】"))
        assertTrue(prompt.contains("星野咖啡店"))
        assertTrue(prompt.contains("wifi 密码 8848coffee"))
        assertTrue(prompt.contains("问题：咖啡店 wifi 密码是什么"))
        assertTrue(prompt.contains("引用搜索结果时用 [1][2] 标注"))
    }
}
