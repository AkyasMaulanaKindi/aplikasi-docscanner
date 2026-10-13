package com.example.docscanner

import android.content.Context
import org.json.JSONObject

/** Pengaturan format dokumen (dipakai untuk preview & ekspor .docx). */
data class Config(
    var bodyFont: String = "Times New Roman",
    var bodySize: Float = 12f,
    var marginTop: Float = 3f,
    var marginBottom: Float = 3f,
    var marginLeft: Float = 4f,
    var marginRight: Float = 3f,
    var h1Font: String = "Times New Roman",
    var h1Size: Float = 14f,
    var h1Bold: Boolean = true,
    var h1Align: String = "Tengah",
    var h2Font: String = "Times New Roman",
    var h2Size: Float = 12f,
    var h2Bold: Boolean = true,
    var h2Align: String = "Kiri",
    var paragraphAlign: String = "Justify",
    var paragraphIndent: Boolean = true
)

object ConfigStore {
    private const val PREF = "doc_config"
    private const val KEY_TEMPLATES = "templates_json"
    const val DEFAULT_NAME = "Default"

    val FONTS = arrayOf("Times New Roman", "Arial", "Calibri", "Cambria", "Georgia", "Verdana")
    val ALIGNS = arrayOf("Kiri", "Tengah", "Kanan", "Justify")

    private fun prefs(ctx: Context) = ctx.getSharedPreferences(PREF, Context.MODE_PRIVATE)

    // ── Konfigurasi AKTIF (yang dipakai preview & ekspor) ──────────────────────
    fun load(ctx: Context): Config {
        val p = prefs(ctx); val d = Config()
        return Config(
            bodyFont = p.getString("bodyFont", d.bodyFont)!!,
            bodySize = p.getFloat("bodySize", d.bodySize),
            marginTop = p.getFloat("marginTop", d.marginTop),
            marginBottom = p.getFloat("marginBottom", d.marginBottom),
            marginLeft = p.getFloat("marginLeft", d.marginLeft),
            marginRight = p.getFloat("marginRight", d.marginRight),
            h1Font = p.getString("h1Font", d.h1Font)!!,
            h1Size = p.getFloat("h1Size", d.h1Size),
            h1Bold = p.getBoolean("h1Bold", d.h1Bold),
            h1Align = p.getString("h1Align", d.h1Align)!!,
            h2Font = p.getString("h2Font", d.h2Font)!!,
            h2Size = p.getFloat("h2Size", d.h2Size),
            h2Bold = p.getBoolean("h2Bold", d.h2Bold),
            h2Align = p.getString("h2Align", d.h2Align)!!,
            paragraphAlign = p.getString("paragraphAlign", d.paragraphAlign)!!,
            paragraphIndent = p.getBoolean("paragraphIndent", d.paragraphIndent)
        )
    }

    fun save(ctx: Context, c: Config) {
        val e = prefs(ctx).edit()
        e.putString("bodyFont", c.bodyFont); e.putFloat("bodySize", c.bodySize)
        e.putFloat("marginTop", c.marginTop); e.putFloat("marginBottom", c.marginBottom)
        e.putFloat("marginLeft", c.marginLeft); e.putFloat("marginRight", c.marginRight)
        e.putString("h1Font", c.h1Font); e.putFloat("h1Size", c.h1Size)
        e.putBoolean("h1Bold", c.h1Bold); e.putString("h1Align", c.h1Align)
        e.putString("h2Font", c.h2Font); e.putFloat("h2Size", c.h2Size)
        e.putBoolean("h2Bold", c.h2Bold); e.putString("h2Align", c.h2Align)
        e.putString("paragraphAlign", c.paragraphAlign)
        e.putBoolean("paragraphIndent", c.paragraphIndent)
        e.apply()
    }

    // ── TEMPLATE (preset bernama, permanen) ────────────────────────────────────
    private fun templatesObj(ctx: Context): JSONObject =
        try { JSONObject(prefs(ctx).getString(KEY_TEMPLATES, "{}")!!) } catch (e: Exception) { JSONObject() }

    /** Daftar nama template; "Default" selalu ada paling depan. */
    fun templateNames(ctx: Context): List<String> {
        val names = mutableListOf(DEFAULT_NAME)
        val t = templatesObj(ctx)
        for (k in t.keys()) if (k != DEFAULT_NAME) names.add(k)
        return names
    }

    /** Muat template menjadi Config. "Default" -> nilai bawaan. */
    fun loadTemplate(ctx: Context, name: String): Config {
        if (name == DEFAULT_NAME) return Config()
        val t = templatesObj(ctx)
        return if (t.has(name)) fromJson(t.getJSONObject(name)) else Config()
    }

    fun saveTemplate(ctx: Context, name: String, c: Config) {
        val t = templatesObj(ctx)
        t.put(name, toJson(c))
        prefs(ctx).edit().putString(KEY_TEMPLATES, t.toString()).apply()
    }

    fun deleteTemplate(ctx: Context, name: String) {
        if (name == DEFAULT_NAME) return
        val t = templatesObj(ctx)
        t.remove(name)
        prefs(ctx).edit().putString(KEY_TEMPLATES, t.toString()).apply()
    }

    private fun toJson(c: Config) = JSONObject().apply {
        put("bodyFont", c.bodyFont); put("bodySize", c.bodySize.toDouble())
        put("marginTop", c.marginTop.toDouble()); put("marginBottom", c.marginBottom.toDouble())
        put("marginLeft", c.marginLeft.toDouble()); put("marginRight", c.marginRight.toDouble())
        put("h1Font", c.h1Font); put("h1Size", c.h1Size.toDouble())
        put("h1Bold", c.h1Bold); put("h1Align", c.h1Align)
        put("h2Font", c.h2Font); put("h2Size", c.h2Size.toDouble())
        put("h2Bold", c.h2Bold); put("h2Align", c.h2Align)
        put("paragraphAlign", c.paragraphAlign); put("paragraphIndent", c.paragraphIndent)
    }

    private fun fromJson(o: JSONObject): Config {
        val d = Config()
        return Config(
            bodyFont = o.optString("bodyFont", d.bodyFont),
            bodySize = o.optDouble("bodySize", d.bodySize.toDouble()).toFloat(),
            marginTop = o.optDouble("marginTop", d.marginTop.toDouble()).toFloat(),
            marginBottom = o.optDouble("marginBottom", d.marginBottom.toDouble()).toFloat(),
            marginLeft = o.optDouble("marginLeft", d.marginLeft.toDouble()).toFloat(),
            marginRight = o.optDouble("marginRight", d.marginRight.toDouble()).toFloat(),
            h1Font = o.optString("h1Font", d.h1Font),
            h1Size = o.optDouble("h1Size", d.h1Size.toDouble()).toFloat(),
            h1Bold = o.optBoolean("h1Bold", d.h1Bold),
            h1Align = o.optString("h1Align", d.h1Align),
            h2Font = o.optString("h2Font", d.h2Font),
            h2Size = o.optDouble("h2Size", d.h2Size.toDouble()).toFloat(),
            h2Bold = o.optBoolean("h2Bold", d.h2Bold),
            h2Align = o.optString("h2Align", d.h2Align),
            paragraphAlign = o.optString("paragraphAlign", d.paragraphAlign),
            paragraphIndent = o.optBoolean("paragraphIndent", d.paragraphIndent)
        )
    }
}
