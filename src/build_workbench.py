"""Inject page scan data URI and glyph JSON into the standalone interactive HTML workbench,
and write a reusable copy into the output directory."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from PIL import Image


def build_workbench(
    template_html: Path,
    image_path: Path,
    json_path: Path,
    output_paths: list[Path],
) -> None:
    html = template_html.read_text(encoding="utf-8")
    meta = json.loads(json_path.read_text(encoding="utf-8"))

    img = Image.open(image_path).convert("L")
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    data_uri = f"data:image/webp;base64,{b64}"

    import re
    if "__PAGE_IMG_SRC__" in html:
        rendered = html.replace("__PAGE_IMG_SRC__", data_uri)
    else:
        rendered, n1 = re.subn(
            r'const PAGE_IMG_SRC = "[^"]*";',
            lambda _: f'const PAGE_IMG_SRC = "{data_uri}";',
            html,
            count=1,
        )
        assert n1 == 1, "Could not locate PAGE_IMG_SRC"

    json_str = json.dumps(meta, separators=(",", ":"))
    if "__GLYPH_JSON__" in rendered:
        rendered = rendered.replace("__GLYPH_JSON__", json_str)
    else:
        rendered, n2 = re.subn(
            r"const DATA = \{.*?\};",
            lambda _: f"const DATA = {json_str};",
            rendered,
            count=1,
            flags=re.S,
        )
        assert n2 == 1, "Could not locate DATA assignment"

    for out in output_paths:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        print(f"Wrote {out} ({len(rendered):,} bytes)")


if __name__ == "__main__":
    artifact_html = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/4f72d321-5ca5-4537-82fd-0ae2f7ba64da/rohonc_page1_table.html"
    )
    project_html = Path("/home/antigravity/rohonc-codex/output/page_001/rohonc_page1_table.html")
    build_workbench(
        template_html=artifact_html,
        image_path=Path("/home/antigravity/rohonc-codex/output/page_001_raw.png"),
        json_path=Path("/home/antigravity/rohonc-codex/output/page_001/page_001_glyphs.json"),
        output_paths=[artifact_html, project_html],
    )
