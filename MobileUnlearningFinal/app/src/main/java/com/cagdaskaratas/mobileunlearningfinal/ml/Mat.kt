package com.cagdaskaratas.mobileunlearningfinal.ml

import kotlin.math.sqrt

class Mat(val rows: Int, val cols: Int, val data: DoubleArray = DoubleArray(rows * cols)) {
    init { require(data.size == rows * cols) }

    fun get(r: Int, c: Int): Double = data[r * cols + c]
    fun set(r: Int, c: Int, v: Double) { data[r * cols + c] = v }

    fun zerosLike(): Mat = Mat(rows, cols)

    fun copy(): Mat = Mat(rows, cols, data.copyOf())

    fun fillZero() { for (i in data.indices) data[i] = 0.0 }

    // y = this @ other  (this: r x k, other: k x c)  -> r x c
    fun matmul(other: Mat): Mat {
        require(cols == other.rows) { "matmul shape mismatch: ${rows}x${cols} @ ${other.rows}x${other.cols}" }
        val out = Mat(rows, other.cols)
        val k = cols
        for (i in 0 until rows) {
            val iOff = i * cols
            val oOff = i * out.cols
            for (kk in 0 until k) {
                val a = data[iOff + kk]
                if (a == 0.0) continue
                val bOff = kk * other.cols
                for (j in 0 until other.cols) {
                    out.data[oOff + j] += a * other.data[bOff + j]
                }
            }
        }
        return out
    }

    // returns transpose
    fun t(): Mat {
        val out = Mat(cols, rows)
        for (i in 0 until rows) {
            for (j in 0 until cols) {
                out.data[j * rows + i] = data[i * cols + j]
            }
        }
        return out
    }

    fun addRowVecInPlace(v: DoubleArray) {
        require(v.size == cols)
        for (i in 0 until rows) {
            val off = i * cols
            for (j in 0 until cols) data[off + j] += v[j]
        }
    }

    fun sumCols(): DoubleArray {
        val out = DoubleArray(cols)
        for (i in 0 until rows) {
            val off = i * cols
            for (j in 0 until cols) out[j] += data[off + j]
        }
        return out
    }

    fun l2NormSq(): Double {
        var s = 0.0
        for (x in data) s += x * x
        return s
    }

    fun scaleInPlace(k: Double) {
        for (i in data.indices) data[i] *= k
    }

    fun negateInPlace() {
        for (i in data.indices) data[i] = -data[i]
    }

    fun addScaledInPlace(other: Mat, k: Double) {
        require(rows == other.rows && cols == other.cols)
        for (i in data.indices) data[i] += k * other.data[i]
    }
}

fun DoubleArray.l2NormSq(): Double {
    var s = 0.0
    for (x in this) s += x * x
    return s
}

fun DoubleArray.scaleInPlace(k: Double) {
    for (i in indices) this[i] *= k
}

fun DoubleArray.negateInPlace() {
    for (i in indices) this[i] = -this[i]
}

fun DoubleArray.addScaledInPlace(other: DoubleArray, k: Double) {
    require(size == other.size)
    for (i in indices) this[i] += k * other[i]
}

fun gatherRows(src: Mat, indices: IntArray): Mat {
    val out = Mat(indices.size, src.cols)
    for ((row, srcIdx) in indices.withIndex()) {
        System.arraycopy(src.data, srcIdx * src.cols, out.data, row * out.cols, src.cols)
    }
    return out
}

fun gatherInts(src: IntArray, indices: IntArray): IntArray {
    val out = IntArray(indices.size)
    for ((i, srcIdx) in indices.withIndex()) out[i] = src[srcIdx]
    return out
}
