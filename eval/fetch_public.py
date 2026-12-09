#!/usr/bin/env python3
"""Download the public test PDFs, render the 40 test pages at 200 dpi, and take each page's PDF text layer
as its reference text.

    python eval/fetch_public.py --out eval/data

Writes:
    data/pdf/<doc>.pdf          downloaded PDFs
    data/pages/<id>.png         page images (200 dpi)
    data/pages_masked/<id>.png  the same pages with everything above the first text line blanked
                                (the law database logo header; identical to pages/ for NIST pages)
    data/gt/<id>.txt            reference text = PyMuPDF page.get_text()

The page list is fixed below (also in eval/pages.csv). The law database regenerates its PDFs, so a later
download can differ from the one we scored (amended articles, page breaks): the SHA-256 of our copies is
listed in REF_SHA256 and a mismatch is reported, not treated as an error.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

import pymupdf

DPI = 200
LAWS = [("A0000002", "中華民國憲法增修條文"), ("B0000001", "民法"), ("I0050021", "個人資料保護法"),
        ("N0030001", "勞動基準法"), ("K0040012", "道路交通管理處罰條例"), ("J0070017", "著作權法"),
        ("J0170001", "消費者保護法"), ("O0100001", "環境基本法"), ("N0030014", "性別平等工作法"),
        ("J0080001", "公司法")]
LAW_PAGES = [1, 2, 3]
NIST = [("nist_csf2", "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf", [4, 5, 6]),
        ("nist_ai_rmf", "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf", [5, 6, 7]),
        ("nist_sp800_63b", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf", [9, 10]),
        ("nist_sp800_207", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf", [10, 11])]
REF_SHA256 = {  # the copies scored on 2026-12-03
    "A0000002": "67f95f56cb686b192c7e81a16cea37cb8c64846cc1f368f8638c3cb85d9dd711",
    "B0000001": "30d75920fa8ca9b514ffceb924c74631645194873f2788a298d9cd6198a13cc7",
    "I0050021": "850702e5cd61d3f9d83ec885e2b70f23c0c2e8ccf492eb47065353b1965cf286",
    "J0070017": "f5f12c17bbf5d6b445320c6716d078e31669410e2000d3a5d4d4fb55b1fc2c0d",
    "J0080001": "4311bf66e4cf13c568efef8e02c6d9cae92eaf9791d5098684b5db9cb3b6cf1b",
    "J0170001": "7bca3fddd1a7bf140a55c3c0a6a1db6184a9ae557b35209a980f9dedb5d70bc0",
    "K0040012": "930703cfcc63949e9aed698cfd4e9a9f0c54bad24c5d6e0325d7e8f27ed2af8f",
    "N0030001": "153819d3816fa033cfe2dadf2b4d246a512ce74976fc0ee23aa8223d75a67b9d",
    "N0030014": "e387a054278b1fcf270bbd40fc607b95cc0d3c1702052f571d49baeac6e3ad87",
    "O0100001": "057f03fb60b9d5c1e719f23db41e43029b0e282942cf444ab196072ad84075dc",
    "nist_ai_rmf": "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1",
    "nist_csf2": "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
    "nist_sp800_207": "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    "nist_sp800_63b": "ccfce7510a1267933f912d023306c6e7d485f21be63d271108b61aad6139127e",
}


def documents():
    for pc, _ in LAWS:
        yield pc, f"https://law.moj.gov.tw/LawClass/FilesType.aspx?DataId={pc}&md=m", LAW_PAGES, f"zh_{pc}"
    for key, url, pages in NIST:
        yield key, url, pages, f"en_{key}"


def download(url, path):
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "sikadeer-ocr-eval"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    data = open(path, "rb").read()
    if not data.startswith(b"%PDF-"):
        sys.exit(f"{url}: not a PDF")
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/data")
    a = ap.parse_args()
    for d in ("pdf", "pages", "pages_masked", "gt"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    n = 0
    for key, url, pages, prefix in documents():
        pdf = os.path.join(a.out, "pdf", f"{key}.pdf")
        sha = download(url, pdf)
        if sha != REF_SHA256[key]:
            print(f"note: {key}.pdf differs from the scored copy (the source was updated); scores may differ")
        doc = pymupdf.open(pdf)
        for p in pages:
            page, pid = doc[p - 1], f"{prefix}_p{p}"
            pix = page.get_pixmap(dpi=DPI)
            pix.save(os.path.join(a.out, "pages", f"{pid}.png"))
            open(os.path.join(a.out, "gt", f"{pid}.txt"), "w", encoding="utf-8").write(page.get_text())
            # masked copy: blank everything above the first text line (6 px margin)
            tops = [l["bbox"][1] for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])
                    if "".join(s["text"] for s in l["spans"]).strip()]
            cut = max(0, int(min(tops) * DPI / 72) - 6) if tops and prefix.startswith("zh_") else 0
            if cut:
                pix.set_rect(pymupdf.IRect(0, 0, pix.width, cut), (255, 255, 255))
            pix.save(os.path.join(a.out, "pages_masked", f"{pid}.png"))
            n += 1
    print(f"{n} pages -> {a.out}")


if __name__ == "__main__":
    main()
