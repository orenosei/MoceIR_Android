package vn.edu.hust.moceir.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import java.util.Locale
import vn.edu.hust.moceir.model.InferenceBenchmark

internal fun formatMs(value: Double) = String.format(Locale.US, "%.1f ms", value)

@Composable
fun BenchmarkPanel(benchmark: InferenceBenchmark, uiTotalMs: Double?) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Benchmark · LiteRT", style = MaterialTheme.typography.titleMedium)
            Text("Backend: ${benchmark.runtime.backend}")
            Text("${benchmark.patches.size} patch · Trung bình inference: ${formatMs(benchmark.averageInferenceMs)}/patch")
            Text("Copy model: ${formatMs(benchmark.assetCopyMs)}")
            Text("Load model trong lượt này: ${formatMs(benchmark.modelLoadMs)}" +
                if (benchmark.sessionReused) " · tái sử dụng session" else "")
            Text("Preprocessing: ${formatMs(benchmark.preprocessingMs)}")
            Text("Inference (tổng session.run): ${formatMs(benchmark.inferenceMs)}")
            Text("Postprocessing/ghép: ${formatMs(benchmark.postprocessingMs)}")
            Text("Tổng pipeline: ${formatMs(benchmark.totalMs)}")
            uiTotalMs?.let { Text("Tổng đến khi có preview: ${formatMs(it)}", color = MaterialTheme.colorScheme.primary) }
            Text("Không gồm chọn/đọc ảnh hoặc lưu PNG.", style = MaterialTheme.typography.bodySmall)
            TextButton(onClick = { expanded = !expanded }) {
                Text(if (expanded) "Ẩn chi tiết patch" else "Chi tiết ${benchmark.patches.size} patch")
            }
            if (expanded) {
                LazyColumn(Modifier.fillMaxWidth().height(240.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(benchmark.patches, key = { it.index }) { patch ->
                        Column {
                            Text("#${patch.index} (${patch.x},${patch.y}) · ${formatMs(patch.inferenceMs)}")
                            Text("pre=${formatMs(patch.preprocessingMs)} · post=${formatMs(patch.postprocessingMs)}",
                                style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }
    }
}
