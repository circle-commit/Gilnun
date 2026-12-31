package com.kojingapla.glass

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Runs the bundled sidewalk YOLO model (`assets/sidewalk_detector.onnx`) on camera frames.
 *
 * Android counterpart of iOS `ObjectDetector.swift`. Frames are letterboxed the way
 * Ultralytics does it (scale to fit with bilinear filtering, centered, gray padding),
 * class-aware NMS follows Ultralytics' `non_max_suppression`, and boxes are mapped back
 * with its `scale_boxes` math, so the results match the PyTorch checkpoint.
 * Pure Kotlin plus ONNX Runtime, so the JVM tests run the same code. Not thread-safe.
 */
class ObjectDetector(modelBytes: ByteArray, threads: Int = 4) : AutoCloseable {
    val confidenceThreshold = DEFAULT_CONFIDENCE_THRESHOLD
    val iouThreshold = 0.5
    val maxDetections = 20

    fun minimumConfidence(label: String): Double = Companion.minimumConfidence(label)

    val labels: List<String>
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val inputWidth: Int
    private val inputHeight: Int
    private val input: FloatArray

    init {
        val options = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
        }
        session = environment.createSession(modelBytes, options)
        inputName = session.inputNames.first()
        val shape = (session.inputInfo.getValue(inputName).info as TensorInfo).shape
        require(shape.size == 4 && shape[1] == 3L) { "unexpected model input ${shape.contentToString()}" }
        inputHeight = shape[2].toInt()
        inputWidth = shape[3].toInt()
        input = FloatArray(3 * inputWidth * inputHeight)

        labels = classNames(session.metadata.customMetadata["names"].orEmpty())
        require(labels.isNotEmpty()) { "model metadata has no class names" }
    }

    /**
     * Detects objects in an upright frame given as ARGB pixels (as from `Bitmap.getPixels`).
     * Boxes are in the frame's pixel coordinates (origin top-left), sorted by confidence.
     */
    fun detect(pixels: IntArray, frameWidth: Int, frameHeight: Int): List<RawDetection> {
        if (frameWidth <= 0 || frameHeight <= 0) return emptyList()
        require(pixels.size >= frameWidth * frameHeight) { "pixel buffer is smaller than the frame" }

        val modelWidth = inputWidth.toDouble()
        val modelHeight = inputHeight.toDouble()
        val gain = min(modelWidth / frameWidth, modelHeight / frameHeight)
        val scaledWidth = Math.rint(frameWidth * gain).toInt()
        val scaledHeight = Math.rint(frameHeight * gain).toInt()
        val left = Math.rint((modelWidth - scaledWidth) / 2 - 0.1).toInt()
        val top = Math.rint((modelHeight - scaledHeight) / 2 - 0.1).toInt()
        letterbox(pixels, frameWidth, frameHeight, scaledWidth, scaledHeight, left, top)

        val output = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, inputHeight.toLong(), inputWidth.toLong())
        ).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                val values = result.get(0) as OnnxTensor
                val shape = values.info.shape
                val buffer = values.floatBuffer
                Prediction(FloatArray(buffer.remaining()).also { buffer.get(it) }, shape[1].toInt(), shape[2].toInt())
            }
        }

        // Ultralytics `scale_boxes`: undo the padding, then the scale, then clip to the frame.
        val padX = Math.rint((modelWidth - frameWidth * gain) / 2 - 0.1)
        val padY = Math.rint((modelHeight - frameHeight * gain) / 2 - 0.1)
        return suppress(output).map { candidate ->
            val box = candidate.box
            RawDetection(
                label = labels[candidate.classIndex],
                confidence = candidate.score.toDouble(),
                bbox = BoundingBox(
                    x1 = clamp((box.x1 - padX) / gain, frameWidth.toDouble()),
                    y1 = clamp((box.y1 - padY) / gain, frameHeight.toDouble()),
                    x2 = clamp((box.x2 - padX) / gain, frameWidth.toDouble()),
                    y2 = clamp((box.y2 - padY) / gain, frameHeight.toDouble())
                )
            )
        }
    }

    override fun close() {
        session.close()
    }

    /** Raw model output: rows are cx, cy, w, h, then one score per class; columns are anchors. */
    private class Prediction(val values: FloatArray, val rows: Int, val anchors: Int) {
        operator fun get(row: Int, anchor: Int): Float = values[row * anchors + anchor]
    }

    private class Candidate(val box: BoundingBox, val score: Float, val classIndex: Int)

    /** Ultralytics `non_max_suppression` with one label per box and class-aware NMS. */
    private fun suppress(prediction: Prediction): List<Candidate> {
        val classCount = min(labels.size, prediction.rows - 4)
        val candidates = ArrayList<Candidate>()
        for (anchor in 0 until prediction.anchors) {
            var bestClass = 0
            var bestScore = Float.NEGATIVE_INFINITY
            for (classIndex in 0 until classCount) {
                val score = prediction[4 + classIndex, anchor]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = classIndex
                }
            }
            val label = labels[bestClass]
            if (bestScore < minimumConfidence(label)) continue

            val centerX = prediction[0, anchor].toDouble()
            val centerY = prediction[1, anchor].toDouble()
            val halfWidth = prediction[2, anchor] / 2.0
            val halfHeight = prediction[3, anchor] / 2.0
            val box = BoundingBox(centerX - halfWidth, centerY - halfHeight, centerX + halfWidth, centerY + halfHeight)
            candidates.add(Candidate(box, bestScore, bestClass))
        }

        candidates.sortByDescending { it.score }
        val kept = ArrayList<Candidate>()
        for (candidate in candidates) {
            val overlaps = kept.any {
                it.classIndex == candidate.classIndex && it.box.intersectionOverUnion(candidate.box) > iouThreshold
            }
            if (!overlaps) {
                kept.add(candidate)
                if (kept.size >= maxDetections) break
            }
        }
        return kept
    }

    /**
     * Writes the frame scaled to `scaledWidth` x `scaledHeight` at (`left`, `top`) on a gray
     * canvas into `input` as normalized planar RGB, like Ultralytics' `LetterBox` (OpenCV
     * `INTER_LINEAR`, pad value 114).
     */
    private fun letterbox(
        pixels: IntArray,
        frameWidth: Int,
        frameHeight: Int,
        scaledWidth: Int,
        scaledHeight: Int,
        left: Int,
        top: Int
    ) {
        val plane = inputWidth * inputHeight
        input.fill(PAD_VALUE)

        val scaleX = frameWidth.toDouble() / scaledWidth
        val scaleY = frameHeight.toDouble() / scaledHeight
        val sourceX0 = IntArray(scaledWidth)
        val sourceX1 = IntArray(scaledWidth)
        val weightX = FloatArray(scaledWidth)
        for (x in 0 until scaledWidth) {
            val position = (x + 0.5) * scaleX - 0.5
            val base = floor(position).toInt()
            weightX[x] = if (base < 0) 0f else (position - base).toFloat()
            sourceX0[x] = base.coerceIn(0, frameWidth - 1)
            sourceX1[x] = (base + 1).coerceIn(0, frameWidth - 1)
        }

        for (y in 0 until scaledHeight) {
            val targetY = top + y
            if (targetY !in 0 until inputHeight) continue
            val position = (y + 0.5) * scaleY - 0.5
            val base = floor(position).toInt()
            val weightY = if (base < 0) 0f else (position - base).toFloat()
            val row0 = base.coerceIn(0, frameHeight - 1) * frameWidth
            val row1 = (base + 1).coerceIn(0, frameHeight - 1) * frameWidth

            for (x in 0 until scaledWidth) {
                val targetX = left + x
                if (targetX !in 0 until inputWidth) continue
                val topLeft = pixels[row0 + sourceX0[x]]
                val topRight = pixels[row0 + sourceX1[x]]
                val bottomLeft = pixels[row1 + sourceX0[x]]
                val bottomRight = pixels[row1 + sourceX1[x]]
                val index = targetY * inputWidth + targetX
                for (channel in 0 until 3) {
                    val shift = 16 - channel * 8
                    val upper = lerp(channelOf(topLeft, shift), channelOf(topRight, shift), weightX[x])
                    val lower = lerp(channelOf(bottomLeft, shift), channelOf(bottomRight, shift), weightX[x])
                    input[channel * plane + index] = lerp(upper, lower, weightY) / 255f
                }
            }
        }
    }

    private fun channelOf(pixel: Int, shift: Int): Float = ((pixel shr shift) and 0xFF).toFloat()

    private fun lerp(start: Float, end: Float, weight: Float): Float = start + (end - start) * weight

    private fun clamp(value: Double, upperBound: Double): Double = max(0.0, min(upperBound, value))

    companion object {
        const val MODEL_ASSET = "sidewalk_detector.onnx"
        const val DEFAULT_CONFIDENCE_THRESHOLD = 0.25
        private const val PAD_VALUE = 114f / 255f

        /**
         * Per-class confidence thresholds calibrated for 34-class YOLO26m v4 across all 5 held-out
         * multi-domain suites (keep in sync with `vision/thresholds.py` and iOS `ObjectDetector.swift`).
         */
        val CLASS_CONFIDENCE_THRESHOLDS: Map<String, Double> = mapOf(
            "person" to 0.22,
            "car" to 0.38,
            "truck" to 0.25,
            "bus" to 0.20,
            "bicycle" to 0.28,
            "motorcycle" to 0.18,
            "scooter" to 0.18,
            "wheelchair" to 0.22,
            "stroller" to 0.25,
            "traffic_light" to 0.45,
            "traffic_sign" to 0.38,
            "pole" to 0.48,
            "bollard" to 0.18,
            "bench" to 0.25,
            "tree_trunk" to 0.32,
            "movable_signage" to 0.40,
            "potted_plant" to 0.18,
            "parking_meter" to 0.30,
            "stop" to 0.40,
            "table" to 0.40,
            "barricade" to 0.18,
            "chair" to 0.55,
            "fire_hydrant" to 0.25,
            "kiosk" to 0.30,
            "carrier" to 0.30,
            "dog" to 0.28,
            "traffic_light_controller" to 0.30,
            "power_controller" to 0.30,
            "traffic_cone" to 0.38,
            "trash" to 0.40,
            "trash_bin" to 0.24,
            "crosswalk" to 0.35,
            "door" to 0.20,
            "stairs" to 0.25
        )

        fun minimumConfidence(label: String): Double =
            CLASS_CONFIDENCE_THRESHOLDS[label] ?: DEFAULT_CONFIDENCE_THRESHOLD

        /** Reads class names from the export metadata, e.g. "{0: 'person', 1: 'car', ...}". */
        fun classNames(names: String): List<String> =
            Regex("""(\d+):\s*'([^']*)'""").findAll(names)
                .map { it.groupValues[1].toInt() to it.groupValues[2] }
                .sortedBy { it.first }
                .map { it.second }
                .toList()
    }
}
