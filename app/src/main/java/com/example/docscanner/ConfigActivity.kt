package com.example.docscanner

import android.os.Bundle
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.TextInputEditText

class ConfigActivity : AppCompatActivity() {

    // form konfigurasi
    private lateinit var bodyFont: AutoCompleteTextView
    private lateinit var bodySize: TextInputEditText
    private lateinit var marginTop: TextInputEditText
    private lateinit var marginBottom: TextInputEditText
    private lateinit var marginLeft: TextInputEditText
    private lateinit var marginRight: TextInputEditText
    private lateinit var h1Font: AutoCompleteTextView
    private lateinit var h1Size: TextInputEditText
    private lateinit var h1Bold: MaterialSwitch
    private lateinit var h1Align: AutoCompleteTextView
    private lateinit var h2Font: AutoCompleteTextView
    private lateinit var h2Size: TextInputEditText
    private lateinit var h2Bold: MaterialSwitch
    private lateinit var h2Align: AutoCompleteTextView
    private lateinit var paragraphAlign: AutoCompleteTextView
    private lateinit var paragraphIndent: MaterialSwitch

    // template
    private lateinit var templatePicker: AutoCompleteTextView
    private lateinit var templateName: TextInputEditText

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_config)
        title = "Konfigurasi"

        bodyFont = findViewById(R.id.bodyFont)
        bodySize = findViewById(R.id.bodySize)
        marginTop = findViewById(R.id.marginTop)
        marginBottom = findViewById(R.id.marginBottom)
        marginLeft = findViewById(R.id.marginLeft)
        marginRight = findViewById(R.id.marginRight)
        h1Font = findViewById(R.id.h1Font)
        h1Size = findViewById(R.id.h1Size)
        h1Bold = findViewById(R.id.h1Bold)
        h1Align = findViewById(R.id.h1Align)
        h2Font = findViewById(R.id.h2Font)
        h2Size = findViewById(R.id.h2Size)
        h2Bold = findViewById(R.id.h2Bold)
        h2Align = findViewById(R.id.h2Align)
        paragraphAlign = findViewById(R.id.paragraphAlign)
        paragraphIndent = findViewById(R.id.paragraphIndent)
        templatePicker = findViewById(R.id.templatePicker)
        templateName = findViewById(R.id.templateName)

        fillDropdown(bodyFont, ConfigStore.FONTS)
        fillDropdown(h1Font, ConfigStore.FONTS)
        fillDropdown(h2Font, ConfigStore.FONTS)
        fillDropdown(h1Align, ConfigStore.ALIGNS)
        fillDropdown(h2Align, ConfigStore.ALIGNS)
        fillDropdown(paragraphAlign, ConfigStore.ALIGNS)
        refreshTemplates(ConfigStore.DEFAULT_NAME)

        bind(ConfigStore.load(this))

        // ── Template ───────────────────────────────────────────────────────
        findViewById<MaterialButton>(R.id.loadTemplate).setOnClickListener {
            val name = templatePicker.text.toString().ifBlank { ConfigStore.DEFAULT_NAME }
            bind(ConfigStore.loadTemplate(this, name))
            toast("Template \"$name\" dimuat. Tekan Simpan untuk menjadikannya aktif.")
        }
        findViewById<MaterialButton>(R.id.deleteTemplate).setOnClickListener {
            val name = templatePicker.text.toString()
            if (name == ConfigStore.DEFAULT_NAME || name.isBlank()) {
                toast("Template Default tidak bisa dihapus."); return@setOnClickListener
            }
            ConfigStore.deleteTemplate(this, name)
            refreshTemplates(ConfigStore.DEFAULT_NAME)
            toast("Template \"$name\" dihapus.")
        }
        findViewById<MaterialButton>(R.id.saveTemplate).setOnClickListener {
            val name = templateName.text.toString().trim()
            if (name.isBlank()) { toast("Isi dulu nama template."); return@setOnClickListener }
            if (name == ConfigStore.DEFAULT_NAME) { toast("Nama \"Default\" dipakai sistem."); return@setOnClickListener }
            ConfigStore.saveTemplate(this, name, collect())
            templateName.setText("")
            refreshTemplates(name)
            toast("Template \"$name\" disimpan.")
        }

        // ── Simpan / Reset konfigurasi AKTIF ─────────────────────────────────
        findViewById<MaterialButton>(R.id.saveButton).setOnClickListener {
            ConfigStore.save(this, collect())
            toast("Konfigurasi disimpan")
            finish()
        }
        findViewById<MaterialButton>(R.id.resetButton).setOnClickListener {
            bind(Config())
            toast("Dikembalikan ke default (belum disimpan)")
        }
    }

    private fun refreshTemplates(select: String) {
        val names = ConfigStore.templateNames(this)
        templatePicker.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, names))
        templatePicker.setText(if (select in names) select else names.first(), false)
    }

    private fun fillDropdown(view: AutoCompleteTextView, items: Array<String>) {
        view.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, items))
    }

    private fun bind(c: Config) {
        bodyFont.setText(c.bodyFont, false)
        bodySize.setText(fmt(c.bodySize))
        marginTop.setText(fmt(c.marginTop)); marginBottom.setText(fmt(c.marginBottom))
        marginLeft.setText(fmt(c.marginLeft)); marginRight.setText(fmt(c.marginRight))
        h1Font.setText(c.h1Font, false); h1Size.setText(fmt(c.h1Size))
        h1Bold.isChecked = c.h1Bold; h1Align.setText(c.h1Align, false)
        h2Font.setText(c.h2Font, false); h2Size.setText(fmt(c.h2Size))
        h2Bold.isChecked = c.h2Bold; h2Align.setText(c.h2Align, false)
        paragraphAlign.setText(c.paragraphAlign, false)
        paragraphIndent.isChecked = c.paragraphIndent
    }

    private fun collect() = Config(
        bodyFont = bodyFont.text.toString().ifBlank { "Times New Roman" },
        bodySize = num(bodySize, 12f),
        marginTop = num(marginTop, 3f), marginBottom = num(marginBottom, 3f),
        marginLeft = num(marginLeft, 4f), marginRight = num(marginRight, 3f),
        h1Font = h1Font.text.toString().ifBlank { "Times New Roman" },
        h1Size = num(h1Size, 14f), h1Bold = h1Bold.isChecked,
        h1Align = h1Align.text.toString().ifBlank { "Tengah" },
        h2Font = h2Font.text.toString().ifBlank { "Times New Roman" },
        h2Size = num(h2Size, 12f), h2Bold = h2Bold.isChecked,
        h2Align = h2Align.text.toString().ifBlank { "Kiri" },
        paragraphAlign = paragraphAlign.text.toString().ifBlank { "Justify" },
        paragraphIndent = paragraphIndent.isChecked
    )

    private fun toast(m: String) = Toast.makeText(this, m, Toast.LENGTH_SHORT).show()
    private fun fmt(v: Float) = if (v == v.toInt().toFloat()) v.toInt().toString() else v.toString()
    private fun num(field: TextInputEditText, def: Float) =
        field.text.toString().replace(',', '.').toFloatOrNull() ?: def
}
