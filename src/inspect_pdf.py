"""Inspect the Rohonc Codex PDF: page count, embedded image specs, and thumbnail previews of the first pages."""

import argparse
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont


def inspect_pdf(pdf_path: Path, out_dir: Path, preview_pages: int = 16) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    print(f"PDF: {pdf_path.name}")
    print(f"Total pages: {len(doc)}")
    print("-" * 72)

    n = min(preview_pages, len(doc))
    thumbs = []
    thumb_w, thumb_h = 260, 360

    for i in range(n):
        page = doc[i]
        rect = page.rect
        images = page.get_images(full=True)
        img_desc = []
        for im in images:
            xref = im[0]
            base = doc.extract_image(xref)
            img_desc.append(f"{base['width']}x{base['height']} ({base['ext']})")
        print(f"Page {i+1:3d} (idx {i:2d}): rect={rect.width:.0f}x{rect.height:.0f} pt | images={img_desc}")

        # Render thumbnail
        pix = page.get_pixmap(dpi=72)
        pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pil_img.thumbnail((thumb_w, thumb_h - 24))
        tile = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
        x_off = (thumb_w - pil_img.width) // 2
        tile.paste(pil_img, (x_off, 24))
        draw = ImageDraw.Draw(tile)
        draw.text((8, 5), f"PDF p.{i+1} (idx {i})", fill=(20, 20, 20))
        thumbs.append(tile)

    # Create contact sheet
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (220, 220, 220))
    for idx, tile in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet.paste(tile, (c * thumb_w, r * thumb_h))

    sheet_path = out_dir / "first_pages_overview.png"
    sheet.save(sheet_path)
    print(f"\nSaved overview contact sheet to {sheet_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=Path("/home/antigravity/rohonc-codex/data/Rohonci_Codex_K_114cs.pdf"))
    parser.add_argument("--out", type=Path, default=Path("/home/antigravity/rohonc-codex/output/inspect"))
    parser.add_argument("--pages", type=int, default=16)
    args = parser.parse_args()
    inspect_pdf(args.pdf, args.out, args.pages)
