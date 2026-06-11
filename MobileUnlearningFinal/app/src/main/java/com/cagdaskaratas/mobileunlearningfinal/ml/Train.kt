package com.cagdaskaratas.mobileunlearningfinal.ml

import java.util.Random
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Numeric-stable softmax + CE loss + gradient on logits.
 * Reduction = 'mean' (PyTorch default) -> gradient = (softmax - one_hot) / N.
 */
fun crossEntropyWithLogits(logits: Mat, y: IntArray): Pair<Double, Mat> {
    val n = logits.rows
    val c = logits.cols
    require(y.size == n)
    val gradLogits = Mat(n, c)
    var lossSum = 0.0
    for (i in 0 until n) {
        // numeric-stable softmax
        var maxLogit = Double.NEGATIVE_INFINITY
        val off = i * c
        for (j in 0 until c) if (logits.data[off + j] > maxLogit) maxLogit = logits.data[off + j]
        var sumExp = 0.0
        for (j in 0 until c) {
            val e = exp(logits.data[off + j] - maxLogit)
            gradLogits.data[off + j] = e
            sumExp += e
        }
        val invSum = 1.0 / sumExp
        for (j in 0 until c) gradLogits.data[off + j] *= invSum
        val pTrue = gradLogits.data[off + y[i]]
        lossSum += -ln(pTrue.coerceAtLeast(1e-12))
        // gradLogits = softmax - one_hot(y), then divide by N at the end
        gradLogits.data[off + y[i]] -= 1.0
    }
    val invN = 1.0 / n
    for (i in gradLogits.data.indices) gradLogits.data[i] *= invN
    return (lossSum / n) to gradLogits
}

/**
 * PyTorch clip_grad_norm_(max_norm) — birebir:
 *   total_norm = sqrt(sum(||g||^2))
 *   if total_norm > max_norm: scale all grads by max_norm / (total_norm + 1e-6)
 *
 * PyTorch'un kaynağında 1e-6 epsilon var; aynı şekilde kullanıyoruz.
 */
fun clipGradNorm(model: AppUsageModel, maxNorm: Double) {
    var sq = 0.0
    for (l in model.linears) {
        sq += l.gradW.l2NormSq()
        sq += l.gradB.l2NormSq()
    }
    val totalNorm = sqrt(sq)
    val coef = maxNorm / (totalNorm + 1e-6)
    if (coef < 1.0) {
        for (l in model.linears) {
            l.gradW.scaleInPlace(coef)
            l.gradB.scaleInPlace(coef)
        }
    }
}

fun flipGrads(model: AppUsageModel) {
    for (l in model.linears) {
        l.gradW.negateInPlace()
        l.gradB.negateInPlace()
    }
}

fun sgdStep(model: AppUsageModel, lr: Double) {
    // p -= lr * p.grad
    for (l in model.linears) {
        l.w.addScaledInPlace(l.gradW, -lr)
        l.b.addScaledInPlace(l.gradB, -lr)
    }
}

fun fisherYatesShuffle(rng: Random, n: Int): IntArray {
    val a = IntArray(n) { it }
    for (i in n - 1 downTo 1) {
        val j = rng.nextInt(i + 1)
        val tmp = a[i]; a[i] = a[j]; a[j] = tmp
    }
    return a
}

data class GaResult(
    val lossHistory: List<Double>,
    val totalTimeSeconds: Double,
    val nRecords: Int,
)

/**
 * Notebook'taki client_based_gradient_ascent Step 1 ile birebir:
 *   - SGD lr=0.001
 *   - epochs = 5
 *   - batch_size = 32, shuffle=True
 *   - CrossEntropy loss (reduction='mean')
 *   - clip_grad_norm_(max_norm=1.0)
 *   - grad flip (param.grad = -param.grad)
 *   - optimizer.step()
 */
fun runGradientAscent(
    model: AppUsageModel,
    X: Mat,
    y: IntArray,
    lr: Double = 0.001,
    epochs: Int = 5,
    batchSize: Int = 32,
    seed: Long = 42L,
    maxNorm: Double = 1.0,
    onEpochEnd: (epoch: Int, avgLoss: Double) -> Unit = { _, _ -> }
): GaResult {
    require(X.rows == y.size)
    val n = X.rows
    val rng = Random(seed)
    val lossHistory = mutableListOf<Double>()
    val t0 = System.nanoTime()

    for (epoch in 0 until epochs) {
        val perm = fisherYatesShuffle(rng, n)
        var epochLoss = 0.0
        var nBatches = 0
        var start = 0
        while (start < n) {
            val end = minOf(start + batchSize, n)
            val idx = perm.copyOfRange(start, end)
            val xb = gatherRows(X, idx)
            val yb = gatherInts(y, idx)

            val logits = model.forward(xb)
            val (loss, gradLogits) = crossEntropyWithLogits(logits, yb)
            epochLoss += loss
            nBatches += 1

            model.zeroGrad()
            model.backward(gradLogits)
            clipGradNorm(model, maxNorm)
            flipGrads(model)
            sgdStep(model, lr)

            start = end
        }
        val avgLoss = epochLoss / nBatches
        lossHistory.add(avgLoss)
        onEpochEnd(epoch, avgLoss)
    }

    val elapsed = (System.nanoTime() - t0) / 1e9
    return GaResult(lossHistory.toList(), elapsed, n)
}
