package com.gemmeh.wearllama.presentation

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class ModelLoadUiState(
    val models: List<ModelSpec> = ModelRepository.ALL_MODELS,
    val modelStates: Map<String, ModelUiState> = emptyMap(),
    val activeDownloadModelId: String? = null,
    val selectedModelId: String? = null,
)

class ModelLoadViewModel(application: Application) : AndroidViewModel(application) {
    private val repository = ModelRepository(application.applicationContext)

    private val _uiState = MutableStateFlow(
        ModelLoadUiState(
            modelStates = ModelRepository.ALL_MODELS.associate { it.id to ModelUiState.NotDownloaded },
        )
    )
    val uiState: StateFlow<ModelLoadUiState> = _uiState.asStateFlow()

    init {
        refreshAllStates()
    }

    fun refreshAllStates() {
        viewModelScope.launch {
            val nextStates = withContext(Dispatchers.IO) {
                _uiState.value.models.associate { spec ->
                    spec.id to repository.currentState(spec)
                }
            }
            _uiState.value = _uiState.value.copy(modelStates = nextStates)
        }
    }

    fun isDownloadInProgress(): Boolean = _uiState.value.activeDownloadModelId != null

    fun markLoadError(modelId: String, message: String = "Model not supported") {
        val current = _uiState.value
        _uiState.value = current.copy(
            selectedModelId = null,
            modelStates = current.modelStates + (modelId to ModelUiState.Error(message)),
        )
    }

    fun clearModelError(modelId: String) {
        val current = _uiState.value
        val existing = current.modelStates[modelId] ?: return
        if (existing is ModelUiState.Error) {
            _uiState.value = current.copy(
                modelStates = current.modelStates + (modelId to ModelUiState.NotDownloaded),
            )
        }
    }

    suspend fun prepareModel(modelId: String): String {
        val current = _uiState.value
        if (current.activeDownloadModelId != null && current.activeDownloadModelId != modelId) {
            error("Another download is already active")
        }

        val model = current.models.firstOrNull { it.id == modelId } ?: error("Unknown model")

        _uiState.value = current.copy(
            selectedModelId = modelId,
            activeDownloadModelId = modelId,
            modelStates = current.modelStates + (modelId to ModelUiState.Downloading(percent = 0)),
        )

        return try {
            val file = repository.ensureDownloaded(model) { percent ->
                val live = _uiState.value
                _uiState.value = live.copy(
                    modelStates = live.modelStates + (modelId to ModelUiState.Downloading(percent)),
                )
            }
            val done = _uiState.value
            _uiState.value = done.copy(
                modelStates = done.modelStates + (modelId to ModelUiState.Downloaded),
                activeDownloadModelId = null,
            )
            file.absolutePath
        } catch (t: Throwable) {
            val failed = _uiState.value
            _uiState.value = failed.copy(
                modelStates = failed.modelStates + (modelId to ModelUiState.Error("Download failed — tap to retry")),
                activeDownloadModelId = null,
            )
            throw t
        }
    }
}
