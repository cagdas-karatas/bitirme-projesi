package com.cagdaskaratas.mobileunlearningfinal.ml

class Linear(val inDim: Int, val outDim: Int) {
    // PyTorch nn.Linear: y = x @ W^T + b ; W shape = (outDim, inDim), b shape = (outDim)
    val w: Mat = Mat(outDim, inDim)
    val b: DoubleArray = DoubleArray(outDim)
    val gradW: Mat = Mat(outDim, inDim)
    val gradB: DoubleArray = DoubleArray(outDim)

    private var lastX: Mat? = null

    fun forward(x: Mat): Mat {
        lastX = x
        // y = x (N, inDim) @ W^T (inDim, outDim)
        val y = x.matmul(w.t())
        y.addRowVecInPlace(b)
        return y
    }

    fun backward(gradY: Mat): Mat {
        val x = lastX ?: error("backward without forward")
        // gradW (outDim, inDim) = gradY^T (outDim, N) @ x (N, inDim)
        val gW = gradY.t().matmul(x)
        // accumulate
        for (i in gradW.data.indices) gradW.data[i] += gW.data[i]
        // gradB (outDim) = sum over batch of gradY
        val gB = gradY.sumCols()
        for (i in gradB.indices) gradB[i] += gB[i]
        // gradX (N, inDim) = gradY (N, outDim) @ W (outDim, inDim)
        return gradY.matmul(w)
    }

    fun zeroGrad() {
        gradW.fillZero()
        for (i in gradB.indices) gradB[i] = 0.0
    }
}

class Relu {
    private var mask: BooleanArray? = null
    private var lastShape: Pair<Int, Int> = 0 to 0

    fun forward(x: Mat): Mat {
        val out = Mat(x.rows, x.cols)
        val m = BooleanArray(x.data.size)
        for (i in x.data.indices) {
            val v = x.data[i]
            if (v > 0.0) { out.data[i] = v; m[i] = true }
        }
        mask = m
        lastShape = x.rows to x.cols
        return out
    }

    fun backward(gradY: Mat): Mat {
        val m = mask ?: error("backward without forward")
        val (r, c) = lastShape
        require(gradY.rows == r && gradY.cols == c)
        val out = Mat(r, c)
        for (i in gradY.data.indices) if (m[i]) out.data[i] = gradY.data[i]
        return out
    }
}

/**
 * AppUsageModel — notebook'taki AppUsageModel ile birebir:
 *   Linear(2,16) -> ReLU -> Linear(16,16) -> ReLU -> Linear(16,4)
 *
 * State dict anahtarları (PyTorch Sequential adlandırması):
 *   model.0.weight, model.0.bias    -> fc1
 *   model.2.weight, model.2.bias    -> fc2  (model.1 = ReLU, parametresiz)
 *   model.4.weight, model.4.bias    -> fc3
 */
class AppUsageModel {
    val fc1 = Linear(2, 16)
    val relu1 = Relu()
    val fc2 = Linear(16, 16)
    val relu2 = Relu()
    val fc3 = Linear(16, 4)

    val linears: List<Linear> get() = listOf(fc1, fc2, fc3)

    fun forward(x: Mat): Mat {
        val h1 = relu1.forward(fc1.forward(x))
        val h2 = relu2.forward(fc2.forward(h1))
        return fc3.forward(h2)
    }

    fun backward(gradLogits: Mat) {
        val g2 = fc3.backward(gradLogits)
        val gh2 = relu2.backward(g2)
        val g1 = fc2.backward(gh2)
        val gh1 = relu1.backward(g1)
        fc1.backward(gh1)
    }

    fun zeroGrad() { linears.forEach { it.zeroGrad() } }

    fun loadStateDict(sd: Map<String, Any>) {
        val mapping = mapOf(
            "model.0.weight" to fc1.w, "model.0.bias" to fc1.b,
            "model.2.weight" to fc2.w, "model.2.bias" to fc2.b,
            "model.4.weight" to fc3.w, "model.4.bias" to fc3.b,
        )
        for ((key, target) in mapping) {
            val src = sd[key] ?: error("missing key in state dict: $key")
            when (target) {
                is Mat -> {
                    @Suppress("UNCHECKED_CAST")
                    val list = src as List<List<Number>>
                    require(list.size == target.rows) { "$key rows: ${list.size} != ${target.rows}" }
                    require(list[0].size == target.cols) { "$key cols: ${list[0].size} != ${target.cols}" }
                    for (i in 0 until target.rows) {
                        for (j in 0 until target.cols) {
                            target.data[i * target.cols + j] = list[i][j].toDouble()
                        }
                    }
                }
                is DoubleArray -> {
                    @Suppress("UNCHECKED_CAST")
                    val list = src as List<Number>
                    require(list.size == target.size) { "$key size: ${list.size} != ${target.size}" }
                    for (i in list.indices) target[i] = list[i].toDouble()
                }
            }
        }
    }

    fun stateDictAsLists(): Map<String, Any> {
        fun matToList(m: Mat): List<List<Double>> =
            (0 until m.rows).map { i -> (0 until m.cols).map { j -> m.data[i * m.cols + j] } }
        return linkedMapOf(
            "model.0.weight" to matToList(fc1.w),
            "model.0.bias"   to fc1.b.toList(),
            "model.2.weight" to matToList(fc2.w),
            "model.2.bias"   to fc2.b.toList(),
            "model.4.weight" to matToList(fc3.w),
            "model.4.bias"   to fc3.b.toList(),
        )
    }
}
