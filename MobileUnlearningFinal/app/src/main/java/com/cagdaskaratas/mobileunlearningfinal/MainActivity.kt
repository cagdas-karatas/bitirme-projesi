package com.cagdaskaratas.mobileunlearningfinal

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.cagdaskaratas.mobileunlearningfinal.ml.AppUsageModel
import com.cagdaskaratas.mobileunlearningfinal.ml.loadCsv
import com.cagdaskaratas.mobileunlearningfinal.ml.loadStateDictJson
import com.cagdaskaratas.mobileunlearningfinal.ml.runGradientAscent
import com.cagdaskaratas.mobileunlearningfinal.ml.saveMetricsJson
import com.cagdaskaratas.mobileunlearningfinal.ml.saveStateDictJson
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var btnStart: Button
    private lateinit var txtStatus: TextView
    private lateinit var txtResult: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        btnStart = findViewById(R.id.btnStart)
        txtStatus = findViewById(R.id.txtStatus)
        txtResult = findViewById(R.id.txtResult)

        btnStart.setOnClickListener {
            btnStart.isEnabled = false
            txtResult.text = ""
            txtStatus.text = "Başlatılıyor..."
            Thread {
                try {
                    runUnlearning()
                } catch (t: Throwable) {
                    runOnUiThread {
                        appendStatus("HATA: ${t.javaClass.simpleName}: ${t.message}")
                        txtResult.text = "Başarısız."
                        btnStart.isEnabled = true
                    }
                }
            }.start()
        }
    }

    private fun runUnlearning() {
        val dir = getExternalFilesDir(null) ?: error("getExternalFilesDir(null) is null")
        val stateFile = File(dir, "global_state.json")
        val csvFile = File(dir, "user1_data.csv")
        val outState = File(dir, "ga_state.json")
        val outMetrics = File(dir, "ga_metrics.json")

        appendStatus("Input dir: ${dir.absolutePath}")
        require(stateFile.exists()) { "global_state.json bulunamadi: ${stateFile.absolutePath}" }
        require(csvFile.exists()) { "user1_data.csv bulunamadi: ${csvFile.absolutePath}" }

        appendStatus("State dict yukleniyor...")
        val sd = loadStateDictJson(stateFile)
        val model = AppUsageModel()
        model.loadStateDict(sd)

        appendStatus("CSV yukleniyor...")
        val ds = loadCsv(csvFile)
        appendStatus("Veri: ${ds.n} kayit")

        val lr = 0.001
        val epochs = 5
        val batchSize = 32
        val maxNorm = 1.0
        val seed = 42L

        appendStatus("Gradient ascent baslıyor (lr=$lr, ep=$epochs, bs=$batchSize, clip=$maxNorm, seed=$seed)...")

        val result = runGradientAscent(
            model = model,
            X = ds.X,
            y = ds.y,
            lr = lr,
            epochs = epochs,
            batchSize = batchSize,
            seed = seed,
            maxNorm = maxNorm,
        ) { epoch, avgLoss ->
            runOnUiThread {
                appendStatus("Epoch ${epoch + 1}/$epochs: avg loss = %.4f".format(avgLoss))
            }
        }

        appendStatus("State dict kaydediliyor: ${outState.name}")
        saveStateDictJson(outState, model.stateDictAsLists())

        appendStatus("Metrikler kaydediliyor: ${outMetrics.name}")
        saveMetricsJson(
            file = outMetrics,
            lossHistory = result.lossHistory,
            totalTimeSeconds = result.totalTimeSeconds,
            nRecords = result.nRecords,
            lr = lr,
            epochs = epochs,
            batchSize = batchSize,
            maxNorm = maxNorm,
            seed = seed,
        )

        val first = result.lossHistory.first()
        val last = result.lossHistory.last()
        val durationStr = "%.3f sn".format(result.totalTimeSeconds)
        val summary = buildString {
            appendLine("TAMAMLANDI")
            appendLine("Sure: $durationStr")
            appendLine("Loss: %.4f -> %.4f".format(first, last))
            appendLine("Cikis: ga_state.json, ga_metrics.json")
        }
        runOnUiThread {
            txtResult.text = summary
            btnStart.isEnabled = true
        }
    }

    private fun appendStatus(line: String) {
        runOnUiThread {
            txtStatus.text = (txtStatus.text.toString() + "\n" + line).trim()
        }
    }
}
