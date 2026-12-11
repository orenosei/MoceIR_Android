package vn.edu.hust.moceir.model

enum class ExecutionTarget(val nativeCode: Int, val label: String) {
    CPU(0, "CPU"),
    GPU(1, "GPU"),
}

enum class SessionPhase { NOT_LOADED, INITIALIZING, READY, FAILED, CLOSED }

data class RuntimeStatus(
    val phase: SessionPhase = SessionPhase.NOT_LOADED,
    val backend: String = "Chưa tạo runtime",
    val requestedTarget: ExecutionTarget = ExecutionTarget.CPU,
    val version: String = "",
    val sessionId: Int = 0,
    val initializationMs: Double = 0.0,
    val warning: String? = null,
)
