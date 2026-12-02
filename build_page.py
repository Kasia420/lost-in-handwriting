"""Bake the trained network and the 1,000 test digits into one self-contained page.

Reads  page_template.html + model/weights.f32.gz + model/digits.u8.gz + model/meta.json
Writes index.html (open it in any browser; no server needed)

Usage:  python build_page.py   (standard library only)
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"


def main():
    html = (HERE / "page_template.html").read_text(encoding="utf-8")
    meta = json.loads((MODEL / "meta.json").read_text())
    page_meta = {k: meta[k] for k in ("architecture", "trained_with", "test_accuracy", "digits_labels", "digits_accuracy")}
    parts = {
        "__WEIGHTS_B64__": base64.b64encode((MODEL / "weights.f32.gz").read_bytes()).decode(),
        "__DIGITS_B64__": base64.b64encode((MODEL / "digits.u8.gz").read_bytes()).decode(),
        "__META_JSON__": json.dumps(page_meta, separators=(",", ":")),
    }
    for key, value in parts.items():
        assert html.count(key) == 1, key
        html = html.replace(key, value)
    out = HERE / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out.name}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
