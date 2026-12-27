package com.gemmeh.wearllama.presentation

import android.content.Context
import android.net.Uri
import android.os.PowerManager
import android.provider.OpenableColumns
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File

data class ModelSpec(
    val id: String,
    val displayName: String,
    val approximateSizeLabel: String,
    val url: String,
)

sealed interface ModelUiState {
    data object NotDownloaded : ModelUiState
    data class Downloading(val percent: Int) : ModelUiState
    data object Downloaded : ModelUiState
    data class Error(val message: String) : ModelUiState
}

class ModelRepository(private val context: Context) {

    private val client = OkHttpClient()

    companion object {
        val GEMMEH_MODEL = ModelSpec(
            id = "gemmeh-q2k",
            displayName = "Gemmeh 1B Q2_K",
            approximateSizeLabel = "~457 MB",
            url = "https://huggingface.co/Ni-co-la-s/gemmeh-it-GGUF/resolve/main/gemmeh-it-Q2_K.gguf",
        )

        val SMOLLM2_MODEL = ModelSpec(
            id = "smollm2-360m-q8",
            displayName = "SmolLM2 360M Instruct Q8",
            approximateSizeLabel = "~386 MB",
            url = "https://huggingface.co/lmstudio-community/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q8_0.gguf",
        )

        val GEMMA3_MODEL = ModelSpec(
            id = "gemma3-1b-q2kl",
            displayName = "Gemma 3 1B Instruct Q2_K_L",
            approximateSizeLabel = "~690 MB",
            url = "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q2_K_L.gguf",
        )

        val ALL_MODELS = listOf(GEMMEH_MODEL, SMOLLM2_MODEL, GEMMA3_MODEL)

        const val LOCAL_PREFIX = "local:"
    }

    fun modelFile(spec: ModelSpec): File = File(modelsDir(), spec.url.substringAfterLast('/'))

    fun localModelFile(fileName: String): File = File(modelsDir(), fileName)

    /**
     * 应用专属外部目录：/sdcard/Android/data/com.gemmeh.wearllama/files/WearLlama/
     * 用户把 gguf 丢这里，adb push 可写，无需任何存储权限
     */
    fun externalModelsDir(): File =
        File(context.getExternalFilesDir(null) ?: context.filesDir, "WearLlama")

    fun ensureExternalDir(): File {
        val dir = externalModelsDir()
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun listLocalModels(): List<ModelSpec> {
        val dirs = listOf(modelsDir(), externalModelsDir())
        return dirs
            .filter { it.isDirectory }
            .flatMap { dir ->
                dir.listFiles()
                    ?.filter { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) && it.length() > 0L }
                    ?.toList()
                    .orEmpty()
            }
            .sortedByDescending { it.lastModified() }
            .map { file ->
                ModelSpec(
                    id = LOCAL_PREFIX + file.absolutePath,
                    displayName = file.name.removeSuffix(".gguf"),
                    approximateSizeLabel = formatSize(file.length()),
                    url = file.absolutePath,
                )
            }
    }

    fun formatSize(bytes: Long): String = when {
        bytes >= 1L shl 30 -> "%.1f GB".format(bytes / (1024.0 * 1024 * 1024))
        bytes >= 1L shl 20 -> "%.0f MB".format(bytes / (1024.0 * 1024))
        else -> "%.0f KB".format(bytes / 1024.0)
    }

    suspend fun currentState(spec: ModelSpec): ModelUiState = withContext(Dispatchers.IO) {
        val file = modelFile(spec)
        if (file.exists() && file.isFile && file.length() > 0L) ModelUiState.Downloaded else ModelUiState.NotDownloaded
    }

    suspend fun ensureDownloaded(
        spec: ModelSpec,
        onProgress: (Int) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        val targetFile = modelFile(spec)
        if (targetFile.exists() && targetFile.isFile && targetFile.length() > 0L) {
            return@withContext targetFile
        }

        modelsDir().mkdirs()
        val partFile = File(targetFile.absolutePath + ".part")

        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WearLlama:DownloadWakeLock")

        try {
            wakeLock.acquire(30 * 60 * 1000L)

            val request = Request.Builder().url(spec.url).build()
            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    throw IllegalStateException("HTTP ${response.code}")
                }

                val body = response.body ?: throw IllegalStateException("Empty response body")
                val totalBytes = body.contentLength().takeIf { it > 0L }

                var downloadedBytes = 0L
                var lastEmitAt = 0L

                body.byteStream().use { input ->
                    partFile.outputStream().use { output ->
                        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                        while (true) {
                            val read = input.read(buffer)
                            if (read < 0) break
                            output.write(buffer, 0, read)
                            downloadedBytes += read

                            if (totalBytes != null) {
                                val now = System.currentTimeMillis()
                                if (now - lastEmitAt >= 200L) {
                                    val percent = ((downloadedBytes * 100L) / totalBytes).toInt().coerceIn(0, 99)
                                    onProgress(percent)
                                    lastEmitAt = now
                                }
                            }
                        }
                        output.flush()
                    }
                }
            }

            if (targetFile.exists()) {
                targetFile.delete()
            }
            if (!partFile.renameTo(targetFile)) {
                throw IllegalStateException("Failed to finalize model file")
            }

            onProgress(100)
            targetFile
        } catch (t: Throwable) {
            partFile.delete()
            throw t
        } finally {
            if (wakeLock.isHeld) {
                wakeLock.release()
            }
        }
    }

    suspend fun importFromUri(
        uri: Uri,
        onProgress: (Int) -> Unit = {},
    ): File = withContext(Dispatchers.IO) {
        val displayName = queryDisplayName(uri) ?: "imported-${System.currentTimeMillis()}.gguf"
        val safeName = displayName
            .substringAfterLast('/')
            .replace(Regex("[\\\\:*?\"<>|]"), "_")
            .let { if (it.endsWith(".gguf", ignoreCase = true)) it else "$it.gguf" }

        val targetFile = File(modelsDir(), safeName)
        modelsDir().mkdirs()
        val partFile = File(targetFile.absolutePath + ".part")

        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WearLlama:ImportWakeLock")

        try {
            wakeLock.acquire(30 * 60 * 1000L)

            val totalBytes = querySize(uri)
            val input = context.contentResolver.openInputStream(uri)
                ?: throw IllegalStateException("Cannot open file")
            input.use { src ->
                partFile.outputStream().use { dst ->
                    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                    var copied = 0L
                    var lastEmitAt = 0L
                    while (true) {
                        val read = src.read(buffer)
                        if (read < 0) break
                        dst.write(buffer, 0, read)
                        copied += read
                        if (totalBytes != null && totalBytes > 0L) {
                            val now = System.currentTimeMillis()
                            if (now - lastEmitAt >= 200L) {
                                onProgress(((copied * 100L) / totalBytes).toInt().coerceIn(0, 99))
                                lastEmitAt = now
                            }
                        }
                    }
                    dst.flush()
                }
            }

            if (partFile.length() <= 0L) {
                throw IllegalStateException("Empty file")
            }

            if (targetFile.exists()) targetFile.delete()
            if (!partFile.renameTo(targetFile)) {
                throw IllegalStateException("Failed to finalize imported model")
            }

            onProgress(100)
            targetFile
        } catch (t: Throwable) {
            partFile.delete()
            throw t
        } finally {
            if (wakeLock.isHeld) wakeLock.release()
        }
    }

    private fun queryDisplayName(uri: Uri): String? =
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getString(0) else null
            }

    private fun querySize(uri: Uri): Long? =
        context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst() && !cursor.isNull(0)) cursor.getLong(0) else null
            }

    private fun modelsDir(): File = File(context.filesDir, "models")
}
