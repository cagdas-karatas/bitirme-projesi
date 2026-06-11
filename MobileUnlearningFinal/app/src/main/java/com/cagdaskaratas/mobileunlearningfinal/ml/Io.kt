package com.cagdaskaratas.mobileunlearningfinal.ml

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.time.Instant
import java.time.ZoneId
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

// Notebook'taki APP_TO_IDX ile birebir
val APP_TO_IDX: Map<String, Int> = mapOf(
    "com.instagram.android" to 0,
    "com.google.android.youtube" to 1,
    "com.linkedin.android" to 2,
    "com.whatsapp" to 3,
)

private val ISTANBUL: ZoneId = ZoneId.of("Europe/Istanbul")

data class Dataset(val X: Mat, val y: IntArray, val n: Int)

/**
 * Notebook'taki load_full_data ile birebir:
 *   timestamp (ms epoch UTC) -> Europe/Istanbul saati + dakika/60
 *   sin_hour = sin(2*pi*h/24), cos_hour = cos(2*pi*h/24)
 *   label = APP_TO_IDX[packageName]
 * Bilinmeyen paketler atlanır (notebook'ta NaN olur ve daha sonra düşer).
 */
fun loadCsv(file: File): Dataset {
    val Xs = ArrayList<Pair<Double, Double>>(8192)
    val ys = ArrayList<Int>(8192)
    file.bufferedReader().use { br ->
        var first = true
        var pkgIdx = 0; var tsIdx = 1
        for (line in br.lineSequence()) {
            if (line.isBlank()) continue
            val parts = line.split(",")
            if (first) {
                first = false
                pkgIdx = parts.indexOf("packageName")
                tsIdx  = parts.indexOf("timestamp")
                require(pkgIdx >= 0 && tsIdx >= 0) { "CSV header missing packageName/timestamp" }
                continue
            }
            val pkg = parts[pkgIdx]
            val ts = parts[tsIdx].toLongOrNull() ?: continue
            val label = APP_TO_IDX[pkg] ?: continue
            val zdt = Instant.ofEpochMilli(ts).atZone(ISTANBUL)
            val h = zdt.hour + zdt.minute / 60.0
            val sinH = sin(2 * PI * h / 24.0)
            val cosH = cos(2 * PI * h / 24.0)
            Xs.add(sinH to cosH)
            ys.add(label)
        }
    }
    val n = Xs.size
    val X = Mat(n, 2)
    val y = IntArray(n)
    for (i in 0 until n) {
        X.data[i * 2] = Xs[i].first
        X.data[i * 2 + 1] = Xs[i].second
        y[i] = ys[i]
    }
    return Dataset(X, y, n)
}

/**
 * Notebook'un save_weights_json formatı: dict { key -> nested list (float) }.
 * Bias = 1D list, weight = 2D list. JSONObject -> Map<String, Any> dönüşü.
 */
fun loadStateDictJson(file: File): Map<String, Any> {
    val text = file.readText()
    val obj = JSONObject(text)
    val out = LinkedHashMap<String, Any>()
    for (key in obj.keys()) {
        val v = obj.get(key)
        out[key] = jsonToNestedList(v)
    }
    return out
}

private fun jsonToNestedList(v: Any): Any {
    return when (v) {
        is JSONArray -> {
            if (v.length() == 0) emptyList<Any>()
            else {
                val first = v.get(0)
                if (first is JSONArray) {
                    val out = ArrayList<List<Double>>(v.length())
                    for (i in 0 until v.length()) {
                        val inner = v.getJSONArray(i)
                        val row = ArrayList<Double>(inner.length())
                        for (j in 0 until inner.length()) row.add(inner.getDouble(j))
                        out.add(row)
                    }
                    out
                } else {
                    val out = ArrayList<Double>(v.length())
                    for (i in 0 until v.length()) out.add(v.getDouble(i))
                    out
                }
            }
        }
        else -> v
    }
}

fun saveStateDictJson(file: File, sd: Map<String, Any>) {
    val obj = JSONObject()
    for ((k, v) in sd) {
        obj.put(k, anyToJson(v))
    }
    file.writeText(obj.toString(2))
}

private fun anyToJson(v: Any): Any {
    return when (v) {
        is List<*> -> {
            val arr = JSONArray()
            for (item in v) arr.put(if (item is List<*>) anyToJson(item) else item)
            arr
        }
        is DoubleArray -> {
            val arr = JSONArray()
            for (x in v) arr.put(x)
            arr
        }
        else -> v
    }
}

fun saveMetricsJson(
    file: File,
    lossHistory: List<Double>,
    totalTimeSeconds: Double,
    nRecords: Int,
    lr: Double,
    epochs: Int,
    batchSize: Int,
    maxNorm: Double,
    seed: Long,
) {
    val o = JSONObject()
    val arr = JSONArray()
    for (l in lossHistory) arr.put(l)
    o.put("loss_history", arr)
    o.put("total_time_seconds", totalTimeSeconds)
    o.put("n_records", nRecords)
    o.put("lr", lr)
    o.put("epochs", epochs)
    o.put("batch_size", batchSize)
    o.put("max_norm", maxNorm)
    o.put("seed", seed)
    o.put("optimizer", "SGD")
    o.put("grad_flip", true)
    o.put("forget_user", "user1")
    file.writeText(o.toString(2))
}
