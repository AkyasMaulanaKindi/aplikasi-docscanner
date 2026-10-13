package com.example.docscanner

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.text.Layout
import android.text.Spannable
import android.text.SpannableString
import android.text.style.LeadingMarginSpan
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.materialswitch.MaterialSwitch
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private lateinit var status: TextView
    private lateinit var previewContainer: LinearLayout
    private lateinit var pickButton: Button
    private lateinit var cameraButton: Button
    private lateinit var reviewButton: MaterialButton
    private lateinit var exportButton: MaterialButton

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private lateinit var recognizer: TextRecognizer

    /** Blok mentah hasil deteksi yang bisa diedit (tipe & sertakan). */
    private class Detected(
        var cls: String,
        var include: Boolean,
        val lines: List<String>,
        var grid: List<List<String>>,
        val png: ByteArray,
        val wPx: Int,
        val hPx: Int
    ) {
        fun flat() = lines.joinToString(" ").replace(Regex("\\s+"), " ").trim()
    }

    private var detected: MutableList<Detected> = mutableListOf()
    private var lastElements: List<DocxExporter.Element>? = null
    private var lastPageNum: String? = null
    private var lastHasH1: Boolean = false

    private val pickImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? -> if (uri != null) processImage(uri) }

    private val requestStorage = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) runExport() else toast("Izin penyimpanan ditolak") }

    private var cameraUri: Uri? = null
    private val takePicture = registerForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { success -> if (success) cameraUri?.let { processImage(it) } }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        status = findViewById(R.id.status)
        previewContainer = findViewById(R.id.previewContainer)
        pickButton = findViewById(R.id.pickButton)
        cameraButton = findViewById(R.id.cameraButton)
        reviewButton = findViewById(R.id.reviewButton)
        exportButton = findViewById(R.id.exportButton)
        pickButton.setOnClickListener { pickImage.launch("image/*") }
        cameraButton.setOnClickListener { openCamera() }
        reviewButton.setOnClickListener { renderEditor() }
        exportButton.setOnClickListener { onExportClicked() }
        findViewById<Button>(R.id.configButton).setOnClickListener {
            startActivity(Intent(this, ConfigActivity::class.java))
        }

        recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

        status.text = "⏳ Memuat model U-Net..."
        Thread {
            try {
                ortEnv = OrtEnvironment.getEnvironment()
                val bytes = assets.open(MODEL_ASSET).use { it.readBytes() }
                ortSession = ortEnv!!.createSession(bytes, OrtSession.SessionOptions())
                runOnUiThread {
                    status.text = "Model siap. Pilih foto dokumen."
                    pickButton.isEnabled = true
                    cameraButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread { status.text = "❌ Gagal memuat model: ${e.message}" }
            }
        }.start()
    }

    override fun onResume() {
        super.onResume()
        lastElements?.let { renderPreview(it) }
    }

    private fun processImage(uri: Uri) {
        setButtons(false)
        status.text = "⏳ Memproses..."
        previewContainer.removeAllViews()
        Thread {
            try {
                val t0 = System.currentTimeMillis()
                val bitmap = decodeUpright(uri, MAX_SIDE)
                val seg = segment(bitmap)
                val blocks = mergeBodyBands(suppressContained(extractBlocks(seg, bitmap.width, bitmap.height)))

                val det = ArrayList<Detected>()
                for (b in blocks) {
                    val cls = CLASS_NAMES.getOrElse(b.classId) { "" }
                    if (cls == "background") continue
                    val (png, w, h) = cropPng(bitmap, b)
                    val lines = ocrLines(bitmap, b)
                    val grid = if (cls == "Tabel") reconstructTable(bitmap, b) else emptyList()
                    det.add(Detected(cls, true, lines, grid, png, w, h))
                }
                val ms = System.currentTimeMillis() - t0
                runOnUiThread {
                    detected = det
                    applyDetected()
                    status.text = "✅ ${det.size} blok terdeteksi (${ms} ms) — ✏️ Periksa Blok untuk koreksi"
                    setButtons(true)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    status.text = "❌ Error: ${e.javaClass.simpleName}: ${e.message}"
                    setButtons(true)
                }
            }
        }.start()
    }

    private fun setButtons(enabled: Boolean) {
        pickButton.isEnabled = enabled
        cameraButton.isEnabled = enabled
        val has = enabled && detected.isNotEmpty()
        reviewButton.isEnabled = has
        exportButton.isEnabled = has
    }

    // ── Terapkan hasil edit blok -> elemen dokumen ───────────────────────────────
    private fun applyDetected() {
        val inc = detected.filter { it.include }
        lastHasH1 = inc.any { it.cls == "Heading1" }
        lastPageNum = inc.firstOrNull { it.cls == "Hallaman" }?.let { it.flat().ifBlank { null } }
        lastElements = buildElements(inc)
        renderPreview(lastElements!!)
        reviewButton.isEnabled = detected.isNotEmpty()
        exportButton.isEnabled = !lastElements.isNullOrEmpty()
    }

    private fun buildElements(inc: List<Detected>): List<DocxExporter.Element> {
        val els = ArrayList<DocxExporter.Element>()
        for (d in inc) {
            when (d.cls) {
                "Gambar", "Rumus" -> els.add(DocxExporter.Element.Image(d.png, d.wPx, d.hPx))
                "Hallaman" -> { /* jadi nomor halaman, bukan isi badan */ }
                "Tabel" -> {
                    if (d.grid.isEmpty()) d.grid = reconstructTableFromPng(d.png)
                    if (d.grid.isNotEmpty()) els.add(DocxExporter.Element.Table(d.grid))
                    else d.flat().let { if (it.isNotEmpty()) els.add(DocxExporter.Element.Text("Paragraf", it)) }
                }
                "Point" -> els.addAll(buildPointElements(d.lines))
                // "Paragraf" TIDAK melewati deteksi daftar: pilihan tipe di Periksa Blok bersifat mutlak,
                // sehingga baris yang kebetulan diawali angka/huruf ("4. ...") tetap jadi paragraf.
                "Paragraf" -> d.flat().let { if (it.isNotEmpty()) els.add(DocxExporter.Element.Text("Paragraf", it)) }
                else -> d.flat().let { if (it.isNotEmpty()) els.add(DocxExporter.Element.Text(d.cls, it)) }
            }
        }
        return els
    }

    /**
     * Ubah baris-baris blok Point menjadi urutan elemen dokumen:
     *  - baris subjudul (mis. "1.4 Batasan Masalah") -> Heading2
     *  - baris berpenanda (1. / a. / A. / 1) ) -> item daftar
     *  - sisanya -> paragraf pengantar
     */
    private fun buildPointElements(lines: List<String>): List<DocxExporter.Element> {
        val out = ArrayList<DocxExporter.Element>()
        val subheading = Regex("^\\d+\\.\\d+\\.?\\s+\\S")
        val marker = Regex("^(\\d{1,2}|[a-zA-Z])[.)]\\s+")
        val items = ArrayList<String>()
        val cur = StringBuilder()
        val lead = StringBuilder()

        fun flushCur() { if (cur.isNotEmpty()) { items.add(cur.toString().trim()); cur.setLength(0) } }
        fun flushItems() {
            flushCur()
            if (items.isNotEmpty()) {
                out.add(DocxExporter.Element.Text("Point", items.joinToString("\n"))); items.clear()
            }
        }
        fun flushLead() {
            if (lead.isNotEmpty()) {
                out.add(DocxExporter.Element.Text("Paragraf", lead.toString().trim())); lead.setLength(0)
            }
        }

        for (raw in lines) {
            val ln = raw.trim()
            if (ln.isEmpty()) continue
            when {
                subheading.containsMatchIn(ln) -> { flushItems(); flushLead(); out.add(DocxExporter.Element.Text("Heading2", ln)) }
                marker.containsMatchIn(ln) -> { flushLead(); flushCur(); cur.append(ln) }
                else -> if (cur.isNotEmpty()) { cur.append(' '); cur.append(ln) } else { if (lead.isNotEmpty()) lead.append(' '); lead.append(ln) }
            }
        }
        flushItems(); flushLead()
        if (out.isEmpty()) out.add(DocxExporter.Element.Text("Paragraf", lines.joinToString(" ").trim()))
        return out
    }

    // ── Editor "Periksa Blok" ────────────────────────────────────────────────────
    private fun renderEditor() {
        if (detected.isEmpty()) return
        previewContainer.removeAllViews()

        val intro = TextView(this).apply {
            text = "Periksa tiap blok: ubah tipe atau matikan \"Sertakan\" untuk membuang noise."
            layoutParams = blockParams()
        }
        previewContainer.addView(intro)

        for (d in detected) {
            val card = MaterialCardView(this).apply {
                layoutParams = blockParams()
                radius = dp(12).toFloat()
                cardElevation = dp(1).toFloat()
            }
            val box = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(12), dp(12), dp(12), dp(12))
            }

            // thumbnail
            val iv = ImageView(this).apply {
                adjustViewBounds = true
                maxHeight = dp(150)
                scaleType = ImageView.ScaleType.FIT_START
                setImageBitmap(BitmapFactory.decodeByteArray(d.png, 0, d.png.size))
            }
            box.addView(iv)

            // cuplikan teks
            val snippet = d.flat()
            if (snippet.isNotBlank()) {
                val tv = TextView(this).apply {
                    text = if (snippet.length > 140) snippet.take(140) + "…" else snippet
                    textSize = 13f
                    setPadding(0, dp(6), 0, dp(6))
                }
                box.addView(tv)
            }

            // baris kontrol: spinner tipe + switch sertakan
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val sp = Spinner(this).apply {
                adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_item, EDIT_CLASSES).also {
                    it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                }
                setSelection(EDIT_CLASSES.indexOf(d.cls).coerceAtLeast(0))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                    override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) { d.cls = EDIT_CLASSES[pos] }
                    override fun onNothingSelected(p: AdapterView<*>?) {}
                }
            }
            val sw = MaterialSwitch(this).apply {
                text = "Sertakan"
                isChecked = d.include
                setOnCheckedChangeListener { _, c -> d.include = c }
            }
            row.addView(sp); row.addView(sw)
            box.addView(row)

            card.addView(box)
            previewContainer.addView(card)
        }

        val apply = MaterialButton(this).apply {
            text = "✅ Terapkan Perubahan"
            layoutParams = blockParams()
            setOnClickListener {
                applyDetected()
                status.text = "✅ Perubahan diterapkan (${lastElements?.size ?: 0} elemen)"
            }
        }
        previewContainer.addView(apply)
    }

    // ── Preview berstruktur ──────────────────────────────────────────────────────
    private fun renderPreview(els: List<DocxExporter.Element>) {
        val cfg = ConfigStore.load(this)
        previewContainer.removeAllViews()
        for (el in els) {
            when (el) {
                is DocxExporter.Element.Text -> addText(el.cls, el.text, cfg)
                is DocxExporter.Element.Table -> addTable(el.rows, cfg)
                is DocxExporter.Element.Image -> addImage(el.png)
            }
        }
    }

    private fun blockParams(): LinearLayout.LayoutParams {
        val lp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        lp.bottomMargin = dp(12)
        return lp
    }

    private fun addText(cls: String, text: String, cfg: Config) {
        if (cls == "Point") { addPoint(text.split("\n"), cfg); return }
        val tv = TextView(this); tv.layoutParams = blockParams()
        when (cls) {
            "Heading1" -> styleHeading(tv, formatHeading1(text), cfg.h1Font, cfg.h1Size, cfg.h1Bold, cfg.h1Align)
            "Heading2" -> styleHeading(tv, text, cfg.h2Font, cfg.h2Size, cfg.h2Bold, cfg.h2Align)
            "Caption" -> {
                tv.text = text; tv.textSize = cfg.bodySize
                tv.typeface = typefaceFor(cfg.bodyFont, false)
                tv.gravity = Gravity.CENTER_HORIZONTAL
            }
            "Kode" -> { tv.text = text; tv.typeface = Typeface.MONOSPACE; tv.textSize = cfg.bodySize }
            else -> styleParagraph(tv, text, cfg, indent = (cls == "Paragraf"))
        }
        previewContainer.addView(tv)
    }

    private fun addTable(rows: List<List<String>>, cfg: Config) {
        val tv = TextView(this); tv.layoutParams = blockParams()
        tv.typeface = Typeface.MONOSPACE
        tv.textSize = (cfg.bodySize - 2f).coerceAtLeast(9f)
        tv.text = rows.joinToString("\n") { it.joinToString("  |  ") }
        previewContainer.addView(tv)
    }

    private fun addImage(png: ByteArray) {
        val iv = ImageView(this); iv.layoutParams = blockParams()
        iv.adjustViewBounds = true
        iv.setImageBitmap(BitmapFactory.decodeByteArray(png, 0, png.size))
        previewContainer.addView(iv)
    }

    private fun addPoint(items: List<String>, cfg: Config) {
        for (item in items) {
            if (item.isBlank()) continue
            val tv = TextView(this)
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            lp.bottomMargin = dp(4)
            tv.layoutParams = lp
            tv.textSize = cfg.bodySize
            tv.typeface = typefaceFor(cfg.bodyFont, false)
            tv.gravity = gravityFor(cfg.paragraphAlign)
            if (cfg.paragraphAlign == "Justify" && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
                tv.justificationMode = Layout.JUSTIFICATION_MODE_INTER_WORD
            val sp = SpannableString(item)
            sp.setSpan(LeadingMarginSpan.Standard(0, dp(22)), 0, sp.length, Spannable.SPAN_INCLUSIVE_INCLUSIVE)
            tv.text = sp
            previewContainer.addView(tv)
        }
    }

    private fun styleHeading(tv: TextView, text: String, font: String, size: Float, bold: Boolean, align: String) {
        tv.text = text; tv.textSize = size
        tv.typeface = typefaceFor(font, bold); tv.gravity = gravityFor(align)
    }

    private fun styleParagraph(tv: TextView, text: String, cfg: Config, indent: Boolean) {
        tv.textSize = cfg.bodySize
        tv.typeface = typefaceFor(cfg.bodyFont, false)
        tv.gravity = gravityFor(cfg.paragraphAlign)
        if (cfg.paragraphAlign == "Justify" && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            tv.justificationMode = Layout.JUSTIFICATION_MODE_INTER_WORD
        if (indent && cfg.paragraphIndent) {
            val px = (1.25f / 2.54f * resources.displayMetrics.xdpi).toInt()
            val sp = SpannableString(text)
            sp.setSpan(LeadingMarginSpan.Standard(px, 0), 0, sp.length, Spannable.SPAN_INCLUSIVE_INCLUSIVE)
            tv.text = sp
        } else tv.text = text
    }

    private fun typefaceFor(font: String, bold: Boolean): Typeface {
        val base = when (font) { "Times New Roman", "Cambria", "Georgia" -> Typeface.SERIF; else -> Typeface.SANS_SERIF }
        return if (bold) Typeface.create(base, Typeface.BOLD) else base
    }

    private fun gravityFor(align: String) = when (align) {
        "Tengah" -> Gravity.CENTER_HORIZONTAL; "Kanan" -> Gravity.END; else -> Gravity.START
    }

    private fun formatHeading1(raw: String): String {
        val t = raw.trim()
        val m = Regex("^(BAB\\s+[IVXLCDM0-9]+)\\s+(.+)$", RegexOption.IGNORE_CASE).find(t)
        return if (m != null) "${m.groupValues[1]}\n${m.groupValues[2]}" else t
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    // ── OCR ──────────────────────────────────────────────────────────────────────
    private fun cropOf(src: Bitmap, b: Block) =
        Bitmap.createBitmap(src, b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0)

    private fun ocrLines(src: Bitmap, b: Block): List<String> {
        if (b.x1 - b.x0 <= 0 || b.y1 - b.y0 <= 0) return emptyList()
        val crop = cropOf(src, b)
        return try {
            val res = Tasks.await(recognizer.process(InputImage.fromBitmap(crop, 0)))
            val out = ArrayList<String>()
            for (blk in res.textBlocks) for (line in blk.lines) {
                val s = line.text.trim(); if (s.isNotEmpty()) out.add(s)
            }
            out
        } catch (e: Exception) { emptyList() } finally { crop.recycle() }
    }

    private fun cropPng(src: Bitmap, b: Block): Triple<ByteArray, Int, Int> {
        val crop = cropOf(src, b)
        val bos = ByteArrayOutputStream()
        crop.compress(Bitmap.CompressFormat.PNG, 100, bos)
        val w = crop.width; val h = crop.height
        crop.recycle()
        return Triple(bos.toByteArray(), w, h)
    }

    private fun reconstructTable(src: Bitmap, b: Block): List<List<String>> {
        val crop = cropOf(src, b)
        return try { reconstructTableBitmap(crop) } finally { crop.recycle() }
    }

    private fun reconstructTableFromPng(png: ByteArray): List<List<String>> {
        val bmp = BitmapFactory.decodeByteArray(png, 0, png.size) ?: return emptyList()
        return try { reconstructTableBitmap(bmp) } finally { bmp.recycle() }
    }

    private fun reconstructTableBitmap(crop: Bitmap): List<List<String>> {
        try {
            val res = Tasks.await(recognizer.process(InputImage.fromBitmap(crop, 0)))
            data class C(val left: Int, val cx: Int, val cy: Int, val h: Int, val text: String)
            val cells = ArrayList<C>()
            for (blk in res.textBlocks) for (line in blk.lines) {
                val bb = line.boundingBox ?: continue
                val s = line.text.trim(); if (s.isEmpty()) continue
                cells.add(C(bb.left, bb.centerX(), bb.centerY(), bb.height(), s))
            }
            if (cells.isEmpty()) return emptyList()

            val medH = cells.map { it.h }.sorted()[cells.size / 2]
            val rowThresh = (medH * 0.6).toInt().coerceAtLeast(6)
            val rows = ArrayList<MutableList<C>>()
            for (c in cells.sortedBy { it.cy }) {
                val last = rows.lastOrNull()
                if (last != null && abs(c.cy - last.map { it.cy }.average()) <= rowThresh) last.add(c)
                else rows.add(mutableListOf(c))
            }

            val gap = (crop.width * 0.10).toInt().coerceAtLeast(20)
            val xs = cells.map { it.cx }.sorted()
            val colCenters = ArrayList<Int>()
            var startCluster = 0
            for (i in 1 until xs.size) {
                if (xs[i] - xs[i - 1] > gap) { colCenters.add((xs[startCluster] + xs[i - 1]) / 2); startCluster = i }
            }
            colCenters.add((xs[startCluster] + xs[xs.size - 1]) / 2)

            return rows.map { row ->
                val cols = MutableList(colCenters.size) { "" }
                for (c in row.sortedBy { it.left }) {
                    var bi = 0; var bd = Int.MAX_VALUE
                    for (k in colCenters.indices) { val d = abs(c.cx - colCenters[k]); if (d < bd) { bd = d; bi = k } }
                    cols[bi] = if (cols[bi].isEmpty()) c.text else cols[bi] + " " + c.text
                }
                cols
            }
        } catch (e: Exception) { return emptyList() }
    }

    // ── Decode gambar ────────────────────────────────────────────────────────────
    private fun decodeUpright(uri: Uri, maxSide: Int): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        val big = maxOf(bounds.outWidth, bounds.outHeight)
        while (big / sample > maxSide * 2) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        var bmp = contentResolver.openInputStream(uri)!!.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: throw IllegalStateException("Gagal membaca gambar")
        val orientation = contentResolver.openInputStream(uri)!!.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }
        val deg = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (deg != 0f) {
            val m = Matrix().apply { postRotate(deg) }
            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }
        val mx = maxOf(bmp.width, bmp.height)
        if (mx > maxSide) {
            val sc = maxSide.toFloat() / mx
            bmp = Bitmap.createScaledBitmap(bmp, (bmp.width * sc).toInt(), (bmp.height * sc).toInt(), true)
        }
        return bmp
    }

    private class Seg(val mask: Array<IntArray>, val s: Int, val top: Int, val left: Int)
    private class Block(val classId: Int, val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    private fun segment(src: Bitmap): Seg {
        val w = src.width; val h = src.height
        val s = maxOf(w, h); val top = (s - h) / 2; val left = (s - w) / 2
        val square = Bitmap.createBitmap(s, s, Bitmap.Config.ARGB_8888)
        Canvas(square).apply { drawColor(Color.WHITE); drawBitmap(src, left.toFloat(), top.toFloat(), null) }
        val input = Bitmap.createScaledBitmap(square, INPUT, INPUT, true)
        square.recycle()
        val px = IntArray(INPUT * INPUT)
        input.getPixels(px, 0, INPUT, 0, 0, INPUT, INPUT)
        input.recycle()
        val plane = INPUT * INPUT
        val buf = FloatBuffer.allocate(3 * plane)
        for (i in 0 until plane) {
            val p = px[i]
            buf.put(i, ((p shr 16) and 0xFF) / 255f)
            buf.put(plane + i, ((p shr 8) and 0xFF) / 255f)
            buf.put(2 * plane + i, (p and 0xFF) / 255f)
        }
        buf.rewind()
        val env = ortEnv!!; val session = ortSession!!
        val shape = longArrayOf(1L, 3L, INPUT.toLong(), INPUT.toLong())
        OnnxTensor.createTensor(env, buf, shape).use { tensor ->
            session.run(mapOf(INPUT_NAME to tensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<IntArray>>
                return Seg(out3d[0], s, top, left)
            }
        }
    }

    private fun extractBlocks(seg: Seg, origW: Int, origH: Int): List<Block> {
        val w = INPUT; val h = INPUT
        val minArea = maxOf((w * h * 0.00015).toInt(), 60)
        val edge = maxOf((minOf(w, h) * 0.015).toInt(), 4)
        val pad = 6
        val result = ArrayList<Block>()
        for (cls in 1 until CLASS_NAMES.size) {
            val binary = BooleanArray(w * h)
            var any = false
            for (y in 0 until h) {
                val row = seg.mask[y]; val base = y * w
                for (x in 0 until w) if (row[x] == cls) { binary[base + x] = true; any = true }
            }
            if (!any) continue
            for (c in components(binary, w, h)) {
                val area = c[4]
                if (area < minArea) continue
                val x = c[0]; val y = c[1]; val bw = c[2] - c[0] + 1; val bh = c[3] - c[1] + 1
                val touches = x <= edge || y <= edge || (x + bw) >= w - edge || (y + bh) >= h - edge
                val tiny = area < minArea * 4
                val strip = touches && ((bw > w * 0.5 && bh < h * 0.08) || (bh > h * 0.5 && bw < w * 0.08))
                if ((touches && tiny) || strip) continue
                val gx0 = (c[0] - pad).coerceAtLeast(0); val gy0 = (c[1] - pad).coerceAtLeast(0)
                val gx1 = (c[2] + pad).coerceAtMost(w - 1); val gy1 = (c[3] + pad).coerceAtMost(h - 1)
                val ox0 = to640OrigX(gx0, seg, origW); val oy0 = to640OrigY(gy0, seg, origH)
                val ox1 = to640OrigX(gx1, seg, origW); val oy1 = to640OrigY(gy1, seg, origH)
                if (ox1 > ox0 && oy1 > oy0) result.add(Block(cls, ox0, oy0, ox1, oy1))
            }
        }
        return result.sortedWith(compareBy({ it.y0 }, { it.x0 }))
    }

    private fun suppressContained(blocks: List<Block>): List<Block> {
        val keep = BooleanArray(blocks.size) { true }
        for (i in blocks.indices) {
            val a = blocks[i]; val areaA = (a.x1 - a.x0).toLong() * (a.y1 - a.y0)
            for (j in blocks.indices) {
                if (i == j) continue
                val b = blocks[j]; val areaB = (b.x1 - b.x0).toLong() * (b.y1 - b.y0)
                if (areaA >= areaB) continue
                val ix0 = maxOf(a.x0, b.x0); val iy0 = maxOf(a.y0, b.y0)
                val ix1 = minOf(a.x1, b.x1); val iy1 = minOf(a.y1, b.y1)
                if (ix1 <= ix0 || iy1 <= iy0) continue
                val inter = (ix1 - ix0).toLong() * (iy1 - iy0)
                if (inter.toDouble() / areaA >= 0.8 && areaA < 0.35 * areaB) { keep[i] = false; break }
            }
        }
        return blocks.filterIndexed { idx, _ -> keep[idx] }
    }

    /**
     * Gabungkan blok teks-badan (Paragraf/Point/Heading2) yang tumpang-tindih
     * secara vertikal (baris yang sama) menjadi satu pita selebar kolom, agar
     * OCR membaca baris utuh (mengatasi paragraf/baris yang terpotong kiri-kanan).
     * Blok yang tersusun vertikal normal tidak beririsan -> tidak tergabung.
     */
    private fun mergeBodyBands(blocks: List<Block>): List<Block> {
        val bodyIdx = blocks.indices.filter { CLASS_NAMES.getOrElse(blocks[it].classId) { "" } in BODY_CLASSES }
        if (bodyIdx.size < 2) return blocks

        val parent = IntArray(blocks.size) { it }
        fun find(x: Int): Int { var r = x; while (parent[r] != r) r = parent[r]; var c = x; while (parent[c] != c) { val n = parent[c]; parent[c] = r; c = n }; return r }
        fun union(a: Int, b: Int) { val ra = find(a); val rb = find(b); if (ra != rb) parent[ra] = rb }

        for (ii in bodyIdx.indices) for (jj in ii + 1 until bodyIdx.size) {
            val a = blocks[bodyIdx[ii]]; val b = blocks[bodyIdx[jj]]
            val ov = minOf(a.y1, b.y1) - maxOf(a.y0, b.y0)
            val minH = minOf(a.y1 - a.y0, b.y1 - b.y0)
            if (minH > 0 && ov >= 0.5 * minH) union(bodyIdx[ii], bodyIdx[jj])
        }

        val colX0 = bodyIdx.minOf { blocks[it].x0 }
        val colX1 = bodyIdx.maxOf { blocks[it].x1 }
        val groups = LinkedHashMap<Int, MutableList<Int>>()
        for (idx in bodyIdx) groups.getOrPut(find(idx)) { ArrayList() }.add(idx)

        val result = ArrayList<Block>()
        for (i in blocks.indices) if (CLASS_NAMES.getOrElse(blocks[i].classId) { "" } !in BODY_CLASSES) result.add(blocks[i])
        for ((_, idxs) in groups) {
            if (idxs.size == 1) { result.add(blocks[idxs[0]]); continue }
            var y0 = Int.MAX_VALUE; var y1 = 0; var bestArea = -1L; var bestCls = blocks[idxs[0]].classId
            for (idx in idxs) {
                val bl = blocks[idx]
                y0 = minOf(y0, bl.y0); y1 = maxOf(y1, bl.y1)
                val area = (bl.x1 - bl.x0).toLong() * (bl.y1 - bl.y0)
                if (area > bestArea) { bestArea = area; bestCls = bl.classId }
            }
            result.add(Block(bestCls, colX0, y0, colX1, y1))
        }
        return result.sortedWith(compareBy({ it.y0 }, { it.x0 }))
    }

    private fun components(binary: BooleanArray, w: Int, h: Int): List<IntArray> {
        val visited = BooleanArray(w * h); val stack = IntArray(w * h); val comps = ArrayList<IntArray>()
        val dx = intArrayOf(1, -1, 0, 0, 1, 1, -1, -1); val dy = intArrayOf(0, 0, 1, -1, 1, -1, 1, -1)
        for (start in 0 until w * h) {
            if (!binary[start] || visited[start]) continue
            var sp = 0; stack[sp++] = start; visited[start] = true
            var minX = w; var minY = h; var maxX = 0; var maxY = 0; var area = 0
            while (sp > 0) {
                val idx = stack[--sp]; val x = idx % w; val y = idx / w
                area++
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                for (k in 0 until 8) {
                    val nx = x + dx[k]; val ny = y + dy[k]
                    if (nx in 0 until w && ny in 0 until h) {
                        val ni = ny * w + nx
                        if (binary[ni] && !visited[ni]) { visited[ni] = true; stack[sp++] = ni }
                    }
                }
            }
            comps.add(intArrayOf(minX, minY, maxX, maxY, area))
        }
        return comps
    }

    private fun to640OrigX(m: Int, seg: Seg, origW: Int) =
        ((m.toLong() * seg.s / INPUT) - seg.left).toInt().coerceIn(0, origW)
    private fun to640OrigY(m: Int, seg: Seg, origH: Int) =
        ((m.toLong() * seg.s / INPUT) - seg.top).toInt().coerceIn(0, origH)

    // ── Kamera ───────────────────────────────────────────────────────────────────
    private fun openCamera() {
        try {
            val file = java.io.File(cacheDir, "capture_${System.currentTimeMillis()}.jpg")
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            cameraUri = uri
            takePicture.launch(uri)
        } catch (e: Exception) {
            toast("Tidak bisa membuka kamera: ${e.message}")
        }
    }

    // ── Ekspor .docx ───────────────────────────────────────────────────────────
    private fun onExportClicked() {
        if (lastElements.isNullOrEmpty()) { toast("Pilih & OCR foto dulu."); return }
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
            != PackageManager.PERMISSION_GRANTED) {
            requestStorage.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        } else runExport()
    }

    private fun runExport() {
        val els = lastElements ?: return
        exportButton.isEnabled = false
        status.text = "⏳ Membuat .docx..."
        Thread {
            try {
                val cfg = ConfigStore.load(this)
                val bytes = DocxExporter.build(els, cfg, lastPageNum, lastHasH1)
                val name = saveToDownloads(bytes)
                runOnUiThread {
                    status.text = "✅ Tersimpan: Download/DocScanner/$name"
                    toast("Tersimpan di Download/DocScanner/$name")
                    exportButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread { status.text = "❌ Gagal ekspor: ${e.message}"; exportButton.isEnabled = true }
            }
        }.start()
    }

    private fun saveToDownloads(bytes: ByteArray): String {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val existing = existingDocxNames()
            val name = nextName { it in existing }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, DocxExporter.mime())
                put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/DocScanner")
            }
            val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Tidak bisa membuat file di Download/DocScanner")
            contentResolver.openOutputStream(uri).use { it!!.write(bytes) }
            name
        } else {
            val dir = java.io.File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "DocScanner")
            if (!dir.exists()) dir.mkdirs()
            val name = nextName { java.io.File(dir, it).exists() }
            java.io.File(dir, name).writeBytes(bytes)
            name
        }
    }

    private fun nextName(exists: (String) -> Boolean): String {
        if (!exists("hasil docscanner.docx")) return "hasil docscanner.docx"
        var i = 0
        while (exists("hasil docscanner$i.docx")) i++
        return "hasil docscanner$i.docx"
    }

    private fun existingDocxNames(): Set<String> {
        val names = HashSet<String>()
        val proj = arrayOf(MediaStore.MediaColumns.DISPLAY_NAME)
        val sel = "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?"
        contentResolver.query(MediaStore.Downloads.EXTERNAL_CONTENT_URI, proj, sel, arrayOf("%DocScanner%"), null)
            ?.use { c ->
                val idx = c.getColumnIndexOrThrow(MediaStore.MediaColumns.DISPLAY_NAME)
                while (c.moveToNext()) names.add(c.getString(idx))
            }
        return names
    }

    private fun toast(m: String) = Toast.makeText(this, m, Toast.LENGTH_LONG).show()

    override fun onDestroy() {
        super.onDestroy()
        ortSession?.close()
        recognizer.close()
    }

    companion object {
        private const val MODEL_ASSET = "document_unet_640.onnx"
        private const val INPUT_NAME = "input"
        private const val INPUT = 640
        private const val MAX_SIDE = 1500

        private val CLASS_NAMES = listOf(
            "background", "Caption", "Gambar", "Hallaman", "Heading1",
            "Heading2", "Kode", "Paragraf", "Point", "Rumus", "Tabel"
        )

        private val EDIT_CLASSES = arrayOf(
            "Paragraf", "Heading1", "Heading2", "Point", "Caption",
            "Kode", "Tabel", "Gambar", "Rumus", "Hallaman"
        )

        private val BODY_CLASSES = setOf("Paragraf", "Point", "Heading2")
    }
}
