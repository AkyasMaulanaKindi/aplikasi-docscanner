package com.example.docscanner

import java.io.ByteArrayOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Membuat file .docx (Word) sebagai paket ZIP berisi XML — tanpa library berat.
 *
 * Mendukung: teks (heading/paragraf/caption/kode), TABEL Word asli (bergaris,
 * header tebal), GAMBAR/RUMUS disisipkan sebagai gambar, dan NOMOR HALAMAN di
 * header (kanan-atas) atau footer (tengah-bawah).
 */
object DocxExporter {

    private const val DOCX_MIME =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    fun mime() = DOCX_MIME

    sealed class Element {
        data class Text(val cls: String, val text: String) : Element()
        data class Table(val rows: List<List<String>>) : Element()
        class Image(val png: ByteArray, val widthPx: Int, val heightPx: Int) : Element()
    }

    fun build(
        elements: List<Element>,
        cfg: Config,
        pageNumber: String?,
        pageNumCenterBottom: Boolean
    ): ByteArray {
        val rels = StringBuilder()
        val media = ArrayList<Pair<String, ByteArray>>()
        val ctOverrides = StringBuilder()
        var hasPng = false
        var relId = 1
        var picId = 1

        val usableTwip = ((21.0 - cfg.marginLeft - cfg.marginRight).coerceAtLeast(2.0) * 567).toInt()
        val usableEmu = ((21.0 - cfg.marginLeft - cfg.marginRight).coerceAtLeast(2.0) * 360000).toLong()

        val body = StringBuilder()
        body.append(DOC_OPEN)

        for (el in elements) {
            when (el) {
                is Element.Text -> body.append(textPara(el, cfg))
                is Element.Table -> body.append(tableXml(el.rows, cfg, usableTwip))
                is Element.Image -> {
                    hasPng = true
                    val rid = "rId${relId++}"
                    val fname = "image${media.size + 1}.png"
                    media.add("word/media/$fname" to el.png)
                    rels.append(
                        "<Relationship Id=\"$rid\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"media/$fname\"/>"
                    )
                    body.append(imageXml(rid, picId++, el.widthPx, el.heightPx, usableEmu))
                }
            }
        }

        var headerPart: String? = null
        var footerPart: String? = null
        var headerRid: String? = null
        var footerRid: String? = null
        if (!pageNumber.isNullOrBlank()) {
            if (pageNumCenterBottom) {
                footerRid = "rId${relId++}"
                footerPart = footerXml(pageNumber.trim(), cfg)
                rels.append("<Relationship Id=\"$footerRid\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer\" Target=\"footer1.xml\"/>")
                ctOverrides.append("<Override PartName=\"/word/footer1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml\"/>")
            } else {
                headerRid = "rId${relId++}"
                headerPart = headerXml(pageNumber.trim(), cfg)
                rels.append("<Relationship Id=\"$headerRid\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/header\" Target=\"header1.xml\"/>")
                ctOverrides.append("<Override PartName=\"/word/header1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml\"/>")
            }
        }

        body.append(sectPr(cfg, headerRid, footerRid))
        body.append("</w:body></w:document>")

        val bos = ByteArrayOutputStream()
        ZipOutputStream(bos).use { zip ->
            entry(zip, "[Content_Types].xml", contentTypes(hasPng, ctOverrides.toString()))
            entry(zip, "_rels/.rels", RELS)
            entry(zip, "word/_rels/document.xml.rels", docRels(rels.toString()))
            entry(zip, "word/document.xml", body.toString())
            headerPart?.let { entry(zip, "word/header1.xml", it) }
            footerPart?.let { entry(zip, "word/footer1.xml", it) }
            for ((path, bytes) in media) { zip.putNextEntry(ZipEntry(path)); zip.write(bytes); zip.closeEntry() }
        }
        return bos.toByteArray()
    }

    private fun entry(zip: ZipOutputStream, name: String, content: String) {
        zip.putNextEntry(ZipEntry(name)); zip.write(content.toByteArray(Charsets.UTF_8)); zip.closeEntry()
    }

    // ── Teks ───────────────────────────────────────────────────────────────────
    private fun textPara(el: Element.Text, cfg: Config): String = when (el.cls) {
        "Heading1" -> paragraph(formatHeading1(el.text), jc(cfg.h1Align), cfg.h1Font, half(cfg.h1Size), cfg.h1Bold, false, 0, null)
        "Heading2" -> paragraph(el.text, jc(cfg.h2Align), cfg.h2Font, half(cfg.h2Size), cfg.h2Bold, false, 0, null)
        "Caption" -> paragraph(el.text, "center", cfg.bodyFont, half(cfg.bodySize), false, false, 0, null)
        "Kode" -> paragraph(el.text, "left", "Courier New", half(cfg.bodySize), false, false, 0, "EEEEEE")
        "Point" -> pointParagraphs(el.text, cfg)
        else -> paragraph(el.text, jc(cfg.paragraphAlign), cfg.bodyFont, half(cfg.bodySize), false, false,
            if (cfg.paragraphIndent) 709 else 0, null)
    }

    private fun paragraph(
        text: String, jcVal: String, font: String, sizeHalf: Int,
        bold: Boolean, italic: Boolean, firstLineTwip: Int, shdFill: String?
    ): String {
        val pPr = StringBuilder("<w:pPr><w:jc w:val=\"$jcVal\"/>")
        if (firstLineTwip > 0) pPr.append("<w:ind w:firstLine=\"$firstLineTwip\"/>")
        if (shdFill != null) pPr.append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"$shdFill\"/>")
        pPr.append("</w:pPr>")
        return "<w:p>$pPr${runs(text, rPr(font, sizeHalf, bold, italic))}</w:p>"
    }

    /** Daftar Point: tiap item satu paragraf dengan indentasi menggantung. */
    private fun pointParagraphs(text: String, cfg: Config): String {
        val sb = StringBuilder()
        for (item in text.split("\n")) {
            if (item.isBlank()) continue
            val pPr = "<w:pPr><w:jc w:val=\"${jc(cfg.paragraphAlign)}\"/>" +
                "<w:ind w:left=\"720\" w:hanging=\"360\"/></w:pPr>"
            sb.append("<w:p>").append(pPr)
                .append(runs(item, rPr(cfg.bodyFont, half(cfg.bodySize), false, false)))
                .append("</w:p>")
        }
        return sb.toString()
    }

    private fun rPr(font: String, sizeHalf: Int, bold: Boolean, italic: Boolean) = buildString {
        append("<w:rPr><w:rFonts w:ascii=\"$font\" w:hAnsi=\"$font\" w:cs=\"$font\"/>")
        if (bold) append("<w:b/>")
        if (italic) append("<w:i/>")
        append("<w:sz w:val=\"$sizeHalf\"/><w:szCs w:val=\"$sizeHalf\"/></w:rPr>")
    }

    /** Runs dengan dukungan line break ("\n" -> <w:br/>). */
    private fun runs(text: String, rPr: String): String {
        val sb = StringBuilder()
        text.split("\n").forEachIndexed { i, part ->
            sb.append("<w:r>").append(rPr)
            if (i > 0) sb.append("<w:br/>")
            sb.append("<w:t xml:space=\"preserve\">").append(esc(part)).append("</w:t></w:r>")
        }
        return sb.toString()
    }

    // ── Tabel ───────────────────────────────────────────────────────────────────
    private fun tableXml(rows: List<List<String>>, cfg: Config, usableTwip: Int): String {
        if (rows.isEmpty()) return ""
        val cols = rows.maxOf { it.size }.coerceAtLeast(1)
        val colW = (usableTwip / cols).coerceAtLeast(500)
        val sb = StringBuilder()
        sb.append("<w:tbl><w:tblPr><w:tblW w:w=\"0\" w:type=\"auto\"/>")
        sb.append("<w:tblBorders>")
        for (side in listOf("top", "left", "bottom", "right", "insideH", "insideV"))
            sb.append("<w:$side w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/>")
        sb.append("</w:tblBorders></w:tblPr>")
        sb.append("<w:tblGrid>")
        repeat(cols) { sb.append("<w:gridCol w:w=\"$colW\"/>") }
        sb.append("</w:tblGrid>")
        rows.forEachIndexed { r, row ->
            val header = r == 0
            sb.append("<w:tr>")
            for (ci in 0 until cols) {
                val cell = row.getOrElse(ci) { "" }
                sb.append("<w:tc><w:tcPr><w:tcW w:w=\"$colW\" w:type=\"dxa\"/></w:tcPr>")
                sb.append("<w:p><w:pPr><w:jc w:val=\"center\"/></w:pPr>")
                sb.append(runs(cell, rPr(cfg.bodyFont, half(cfg.bodySize), header, false)))
                sb.append("</w:p></w:tc>")
            }
            sb.append("</w:tr>")
        }
        sb.append("</w:tbl>")
        // paragraf kosong setelah tabel (Word butuh ini agar rapi)
        sb.append("<w:p/>")
        return sb.toString()
    }

    // ── Gambar ──────────────────────────────────────────────────────────────────
    private fun imageXml(rid: String, picId: Int, wPx: Int, hPx: Int, usableEmu: Long): String {
        var cx = wPx.toLong() * 9525
        var cy = hPx.toLong() * 9525
        if (cx > usableEmu && cx > 0) {
            val scale = usableEmu.toDouble() / cx
            cx = usableEmu; cy = (cy * scale).toLong()
        }
        return "<w:p><w:pPr><w:jc w:val=\"center\"/></w:pPr><w:r><w:drawing>" +
            "<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\">" +
            "<wp:extent cx=\"$cx\" cy=\"$cy\"/>" +
            "<wp:effectExtent l=\"0\" t=\"0\" r=\"0\" b=\"0\"/>" +
            "<wp:docPr id=\"$picId\" name=\"Gambar$picId\"/>" +
            "<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect=\"1\"/></wp:cNvGraphicFramePr>" +
            "<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">" +
            "<pic:pic><pic:nvPicPr><pic:cNvPr id=\"$picId\" name=\"Gambar$picId\"/><pic:cNvPicPr/></pic:nvPicPr>" +
            "<pic:blipFill><a:blip r:embed=\"$rid\"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>" +
            "<pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"$cx\" cy=\"$cy\"/></a:xfrm>" +
            "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></pic:spPr>" +
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    }

    // ── Header / Footer (nomor halaman) ──────────────────────────────────────────
    private fun headerXml(text: String, cfg: Config) =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<w:hdr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">" +
        "<w:p><w:pPr><w:jc w:val=\"right\"/></w:pPr>" +
        runs(text, rPr(cfg.bodyFont, half(cfg.bodySize), false, false)) +
        "</w:p></w:hdr>"

    private fun footerXml(text: String, cfg: Config) =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<w:ftr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">" +
        "<w:p><w:pPr><w:jc w:val=\"center\"/></w:pPr>" +
        runs(text, rPr(cfg.bodyFont, half(cfg.bodySize), false, false)) +
        "</w:p></w:ftr>"

    private fun sectPr(cfg: Config, headerRid: String?, footerRid: String?): String {
        val sb = StringBuilder("<w:sectPr>")
        if (headerRid != null) sb.append("<w:headerReference w:type=\"default\" r:id=\"$headerRid\"/>")
        if (footerRid != null) sb.append("<w:footerReference w:type=\"default\" r:id=\"$footerRid\"/>")
        sb.append("<w:pgSz w:w=\"11906\" w:h=\"16838\"/>")
        sb.append("<w:pgMar w:top=\"${tw(cfg.marginTop)}\" w:right=\"${tw(cfg.marginRight)}\"")
        sb.append(" w:bottom=\"${tw(cfg.marginBottom)}\" w:left=\"${tw(cfg.marginLeft)}\"")
        sb.append(" w:header=\"708\" w:footer=\"708\" w:gutter=\"0\"/>")
        sb.append("</w:sectPr>")
        return sb.toString()
    }

    // ── util ─────────────────────────────────────────────────────────────────────
    private fun formatHeading1(raw: String): String {
        val t = raw.trim()
        val m = Regex("^(BAB\\s+[IVXLCDM0-9]+)\\s+(.+)$", RegexOption.IGNORE_CASE).find(t)
        return if (m != null) "${m.groupValues[1]}\n${m.groupValues[2]}" else t
    }

    private fun jc(align: String) = when (align) {
        "Tengah" -> "center"; "Kanan" -> "right"; "Justify" -> "both"; else -> "left"
    }

    private fun half(pt: Float) = (pt * 2).toInt()
    private fun tw(cm: Float) = (cm * 567).toInt()
    private fun esc(s: String) = s.replace("&", "&amp;").replace("<", "&lt;")
        .replace(">", "&gt;").replace("\"", "&quot;")

    private fun contentTypes(hasPng: Boolean, overrides: String) =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">" +
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>" +
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>" +
        (if (hasPng) "<Default Extension=\"png\" ContentType=\"image/png\"/>" else "") +
        "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>" +
        overrides + "</Types>"

    private fun docRels(inner: String) =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">" +
        inner + "</Relationships>"

    private const val DOC_OPEN =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<w:document " +
        "xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" " +
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" " +
        "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\" " +
        "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" " +
        "xmlns:pic=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">" +
        "<w:body>"

    private const val RELS =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>" +
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">" +
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>" +
        "</Relationships>"
}
