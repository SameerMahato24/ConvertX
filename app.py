#!/usr/bin/env python3
"""
PocketKit - a self-hosted toolbox website (images, PDFs, data, developer, text, utilities).

Run:
    pip install -r requirements.txt
    python app.py            ->  http://127.0.0.1:5000

How it works
  * Text/developer/utility tools run in your browser (JavaScript, defined below as small snippets).
  * File tools (images, PDF, CSV, ZIP) run in Python on YOUR machine via /api/<tool-id>.
  * Upload chunks and large results are buffered in a temporary directory, then removed after use or expiration.

To add a tool, append one line to TOOLS using C(...) (browser) or S(...) (Python).
"""

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import namedtuple
from urllib.parse import quote, unquote

import pandas as pd
from flask import Flask, Response, abort, jsonify, make_response, request
from PIL import Image, ImageOps, ExifTags
from pypdf import PdfReader, PdfWriter

app = Flask(__name__)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 512 * 1024
UPLOAD_SESSION_TTL = 30 * 60
TRANSFER_ROOT = os.environ.get("CONVERTX_TRANSFER_DIR", os.path.join(tempfile.gettempdir(), "convertx-transfer"))
UPLOAD_LOCK = threading.Lock()
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 1024  # allow multipart headers around a 200 MB payload

File = namedtuple("File", "data name mime")


class ToolError(Exception):
    """A problem the user can fix (shown as-is in the UI)."""


# --------------------------------------------------------------------------- helpers
def _stem(n):
    return os.path.splitext(n)[0]


def _int(v, default, lo=None, hi=None):
    try:
        x = int(float(v))
    except (TypeError, ValueError):
        x = default
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def _bool(v):
    return str(v).lower() in ("1", "true", "on", "yes")


def _zip(items):
    buf, seen = io.BytesIO(), {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in items:
            if name in seen:
                seen[name] += 1
                base, ext = os.path.splitext(name)
                name = f"{base}-{seen[name]}{ext}"
            else:
                seen[name] = 0
            z.writestr(name, data)
    return buf.getvalue()


def _bundle(out, zipname="results.zip"):
    """out: list of (name, bytes, mime). One file -> itself, many -> a ZIP."""
    if len(out) == 1:
        n, d, m = out[0]
        return File(d, n, m)
    return File(_zip([(n, d) for n, d, _ in out]), zipname, "application/zip")


# --------------------------------------------------------------------------- images
FORMATS = {
    "jpeg": ("JPEG", "jpg", "image/jpeg"),
    "png": ("PNG", "png", "image/png"),
    "webp": ("WEBP", "webp", "image/webp"),
    "gif": ("GIF", "gif", "image/gif"),
    "bmp": ("BMP", "bmp", "image/bmp"),
    "tiff": ("TIFF", "tiff", "image/tiff"),
}


def _save(img, fmt, quality=85):
    if fmt not in FORMATS:
        fmt = "png"
    pil, ext, mime = FORMATS[fmt]
    if fmt in ("jpeg", "bmp") and img.mode not in ("RGB", "L"):
        rgba = img.convert("RGBA")  # flatten transparency onto white
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    kw = {}
    if fmt == "jpeg":
        kw = dict(quality=quality, optimize=True, progressive=True)
    elif fmt == "webp":
        kw = dict(quality=quality, method=6)
    elif fmt == "png":
        kw = dict(optimize=True)
    elif fmt == "gif":
        kw = dict(optimize=True)
    elif fmt == "tiff":
        kw = dict(compression="tiff_adobe_deflate")
    buf = io.BytesIO()
    img.save(buf, pil, **kw)
    return buf.getvalue(), ext, mime


def _animated_image(name, data):
    """Return copied frames and playback metadata for an animated image, if present."""
    try:
        im = Image.open(io.BytesIO(data))
        fmt = (im.format or "PNG").lower()
        count = getattr(im, "n_frames", 1)
        if count <= 1:
            return None
        frames, durations = [], []
        loop = im.info.get("loop", 0)
        for index in range(count):
            im.seek(index)
            durations.append(im.info.get("duration", 100))
            frames.append(ImageOps.exif_transpose(im.copy()))
        return ("jpeg" if fmt == "mpo" else fmt), frames, durations, loop
    except Exception:
        return None


def _save_animation(frames, fmt, durations, loop, quality=85):
    if fmt not in ("gif", "png", "webp"):
        return _save(frames[0], fmt, quality)
    pil, ext, mime = FORMATS[fmt]
    out_frames = [frame.convert("RGBA") for frame in frames]
    buf = io.BytesIO()
    kw = {"save_all": True, "append_images": out_frames[1:], "duration": durations, "loop": loop}
    if fmt == "gif":
        kw.update(disposal=2, optimize=True)
    elif fmt == "webp":
        kw.update(quality=quality, method=6)
    out_frames[0].save(buf, pil, **kw)
    return buf.getvalue(), ext, mime


def _open_images(files):
    for name, data in files:
        try:
            im = Image.open(io.BytesIO(data))
            fmt = (im.format or "PNG").lower()
            im.load()
        except Exception:
            raise ToolError(f"“{name}” isn’t an image this tool can read.")
        yield name, ("jpeg" if fmt == "mpo" else fmt), ImageOps.exif_transpose(im)


def _image_job(files, fn, suffix=""):
    out = []
    for name, original in files:
        animation = _animated_image(name, original)
        if animation:
            fmt, frames, durations, loop = animation
            results = [fn(frame.copy(), fmt) for frame in frames]
            _, ext, mime = results[0]
            out_fmt = {value[1]: key for key, value in FORMATS.items()}.get(ext)
            if out_fmt in ("gif", "png", "webp"):
                rendered = []
                for data, _, _ in results:
                    image = Image.open(io.BytesIO(data))
                    image.load()
                    rendered.append(image.copy())
                data, ext, mime = _save_animation(rendered, out_fmt, durations, loop, 92)
            else:
                data, ext, mime = results[0]
        else:
            name_, fmt, im = next(_open_images([(name, original)]))
            data, ext, mime = fn(im, fmt)
        out.append((f"{_stem(name)}{suffix}.{ext}", data, mime))
    return _bundle(out)


def img_compress(files, o):
    q = _int(o.get("quality"), 80, 1, 100)
    target = o.get("format", "auto")
    out = []
    for name, original in files:
        animation = _animated_image(name, original)
        if animation:
            fmt, frames, durations, loop = animation
            im = frames[0]
        else:
            _, fmt, im = next(_open_images([(name, original)]))
            frames, durations, loop = None, None, None
        formats = [target] if target in ("jpeg", "png", "webp") else list(
            dict.fromkeys([fmt if fmt in ("jpeg", "png", "webp") else "webp", "webp"])
        )
        candidates = []
        for f in formats:
            source_frames = frames or [im]
            work_frames = []
            for frame in source_frames:
                work = frame.copy()
                if f == "png" and q < 90:
                    work = work.convert("RGBA").quantize(
                        colors=max(16, int(256 * q / 100)), method=2
                    )
                work_frames.append(work)
            if frames and f in ("gif", "png", "webp"):
                result = _save_animation(work_frames, f, durations, loop, q)
            else:
                result = _save(work_frames[0], f, q)
            candidates.append(result)
        if target == "auto":
            smaller = [candidate for candidate in candidates if len(candidate[0]) < len(original)]
            if smaller:
                data, ext, mime = min(smaller, key=lambda item: len(item[0]))
            else:
                source = FORMATS.get(fmt, FORMATS["png"])
                data, ext, mime = original, source[1], source[2]
        else:
            data, ext, mime = min(candidates, key=lambda item: len(item[0]))
        out.append((f"{_stem(name)}-compressed.{ext}", data, mime))
    return _bundle(out)


def img_convert(files, o):
    target = o.get("format", "png")
    out = []
    for name, original in files:
        animation = _animated_image(name, original)
        if animation and target in ("gif", "png", "webp"):
            _, frames, durations, loop = animation
            data, ext, mime = _save_animation(frames, target, durations, loop, 92)
        else:
            _, fmt, im = next(_open_images([(name, original)]))
            data, ext, mime = _save(im, target, 92)
        out.append((f"{_stem(name)}.{ext}", data, mime))
    return _bundle(out)


def img_resize(files, o):
    mode = o.get("mode", "pixels")

    def fn(im, fmt):
        w, h = im.size
        if mode == "percent":
            p = _int(o.get("percent"), 50, 1, 1000) / 100
            nw, nh = round(w * p), round(h * p)
        else:
            tw, th = _int(o.get("width"), 0, 0, 20000), _int(
                o.get("height"), 0, 0, 20000
            )
            if not tw and not th:
                raise ToolError("Enter a width, a height, or both.")
            if tw and th and not _bool(o.get("keep")):
                nw, nh = tw, th
            elif tw and th:
                r = min(tw / w, th / h)
                nw, nh = round(w * r), round(h * r)
            elif tw:
                nw, nh = tw, round(h * tw / w)
            else:
                nw, nh = round(w * th / h), th
        return _save(im.resize((max(1, nw), max(1, nh)), Image.LANCZOS), fmt, 92)

    return _image_job(files, fn, "-resized")


def img_rotate(files, o):
    angle = _int(o.get("angle"), 90)
    flip = o.get("flip", "none")

    def fn(im, fmt):
        if angle % 360:
            im = im.rotate(-angle, expand=True)
        if flip == "horizontal":
            im = ImageOps.mirror(im)
        elif flip == "vertical":
            im = ImageOps.flip(im)
        return _save(im, fmt, 92)

    return _image_job(files, fn, "-rotated")


def img_strip(files, o):
    def fn(im, fmt):
        if im.mode == "P":
            im = im.convert("RGBA")
        clean = Image.frombytes(
            im.mode, im.size, im.tobytes()
        )  # pixels only, no metadata
        return _save(clean, fmt, 95)

    return _image_job(files, fn, "-clean")


def img_metadata(files, o):
    rows = []
    summary = {}
    for name, data in files:
        try:
            im = Image.open(io.BytesIO(data))
        except Exception:
            raise ToolError(f"“{name}” isn’t an image this tool can read.")
        summary[name] = (
            f"{im.format}, {im.width}×{im.height}px, mode {im.mode}, {len(data):,} bytes"
        )
        exif = im.getexif()
        merged = dict(exif)
        for ifd_id in (0x8769, 0x8825):  # Exif sub-IFD and GPS
            try:
                merged.update({(ifd_id, k): v for k, v in exif.get_ifd(ifd_id).items()})
            except Exception:
                pass
        for tag, val in merged.items():
            if isinstance(tag, tuple):
                table = ExifTags.GPSTAGS if tag[0] == 0x8825 else ExifTags.TAGS
                label = ("GPS " if tag[0] == 0x8825 else "") + str(
                    table.get(tag[1], tag[1])
                )
            else:
                label = str(ExifTags.TAGS.get(tag, tag))
            if isinstance(val, bytes):
                val = f"<{len(val)} bytes>"
            rows.append([name, label, str(val)[:200]])
    if not rows:
        summary["EXIF"] = "No EXIF metadata found."
    return {
        "summary": summary,
        "table": {"columns": ["File", "Tag", "Value"], "rows": rows},
    }


def images_to_pdf(files, o):
    pages = [im.convert("RGB") for _, _, im in _open_images(files)]
    buf = io.BytesIO()
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:], resolution=100.0)
    return File(buf.getvalue(), "images.pdf", "application/pdf")


# --------------------------------------------------------------------------- PDF
def _reader(name, data, password=None):
    try:
        r = PdfReader(io.BytesIO(data))
    except Exception:
        raise ToolError(f"“{name}” isn’t a readable PDF.")
    if r.is_encrypted and not r.decrypt(password or ""):
        raise ToolError(
            f"“{name}” is password-protected. Use Unlock PDF with its password."
        )
    return r


def _pdf_bytes(w):
    b = io.BytesIO()
    w.write(b)
    return b.getvalue()


def _pages(spec, n):
    """'1-3, 5, 8-' -> zero-based page indexes."""
    out = []
    for part in re.split(r"[,\s]+", (spec or "").strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d*)-(\d*)", part)
        if m:
            a, b = int(m[1] or 1), int(m[2] or n)
        elif part.isdigit():
            a = b = int(part)
        else:
            raise ToolError(f"“{part}” isn’t a page number or range. Try 1-3, 5, 8-")
        if a < 1 or b > n or a > b:
            raise ToolError(f"Pages “{part}” are outside this document (1–{n}).")
        out.extend(range(a - 1, b))
    return out


def pdf_merge(files, o):
    if len(files) < 2:
        raise ToolError("Add at least two PDFs to merge.")
    w = PdfWriter()
    for name, data in files:
        w.append(_reader(name, data))
    return File(_pdf_bytes(w), "merged.pdf", "application/pdf")


def pdf_split(files, o):
    name, data = files[0]
    r = _reader(name, data)
    n = len(r.pages)
    mode = o.get("mode", "every")
    if mode == "every":
        groups = [[i] for i in range(n)]
    elif mode == "chunk":
        k = _int(o.get("chunk"), 5, 1, n)
        groups = [list(range(i, min(i + k, n))) for i in range(0, n, k)]
    else:
        groups = [
            _pages(p, n) for p in re.split(r"\s*,\s*", o.get("ranges", "")) if p.strip()
        ]
        if not groups:
            raise ToolError("Enter at least one range, like 1-3, 4-6.")
    out = []
    for k, g in enumerate(groups, 1):
        w = PdfWriter()
        for i in g:
            w.add_page(r.pages[i])
        out.append((f"{_stem(name)}-part{k}.pdf", _pdf_bytes(w), "application/pdf"))
    return _bundle(out, f"{_stem(name)}-split.zip")


def pdf_extract(files, o):
    name, data = files[0]
    r = _reader(name, data)
    idx = _pages(o.get("pages"), len(r.pages))
    if not idx:
        raise ToolError("Enter the pages to keep, like 1-3, 5.")
    w = PdfWriter()
    for i in idx:
        w.add_page(r.pages[i])
    return File(_pdf_bytes(w), f"{_stem(name)}-extract.pdf", "application/pdf")


def pdf_delete(files, o):
    name, data = files[0]
    r = _reader(name, data)
    drop = set(_pages(o.get("pages"), len(r.pages)))
    if not drop:
        raise ToolError("Enter the pages to delete, like 2, 4-5.")
    keep = [i for i in range(len(r.pages)) if i not in drop]
    if not keep:
        raise ToolError("That would delete every page.")
    w = PdfWriter()
    for i in keep:
        w.add_page(r.pages[i])
    return File(_pdf_bytes(w), f"{_stem(name)}-trimmed.pdf", "application/pdf")


def pdf_rotate(files, o):
    name, data = files[0]
    r = _reader(name, data)
    angle = _int(o.get("angle"), 90)
    targets = (
        set(_pages(o.get("pages"), len(r.pages)))
        if (o.get("pages") or "").strip()
        else set(range(len(r.pages)))
    )
    w = PdfWriter()
    for i, p in enumerate(r.pages):
        w.add_page(p)
        if i in targets:
            w.pages[-1].rotate(angle)
    return File(_pdf_bytes(w), f"{_stem(name)}-rotated.pdf", "application/pdf")


def pdf_compress(files, o):
    name, data = files[0]
    r = _reader(name, data)
    w = PdfWriter(clone_from=r)
    for p in w.pages:
        p.compress_content_streams()
    try:
        w.compress_identical_objects(remove_identicals=True, remove_orphans=True)
    except Exception:
        pass
    out = _pdf_bytes(w)
    if len(out) >= len(data):  # never hand back something bigger
        out = data
    return File(out, f"{_stem(name)}-compressed.pdf", "application/pdf")


def pdf_unlock(files, o):
    name, data = files[0]
    r = _reader(name, data, o.get("password"))
    w = PdfWriter(clone_from=r)
    return File(_pdf_bytes(w), f"{_stem(name)}-unlocked.pdf", "application/pdf")


def pdf_text(files, o):
    name, data = files[0]
    r = _reader(name, data)
    parts = [
        f"--- Page {i} ---\n{(p.extract_text() or '').strip()}"
        for i, p in enumerate(r.pages, 1)
    ]
    return File(
        "\n\n".join(parts).encode("utf-8"),
        f"{_stem(name)}.txt",
        "text/plain; charset=utf-8",
    )


def pdf_info(files, o):
    name, data = files[0]
    r = PdfReader(io.BytesIO(data))
    encrypted = r.is_encrypted
    if encrypted:
        r.decrypt("")
    s = {
        "File": name,
        "Size": f"{len(data):,} bytes",
        "Encrypted": "yes" if encrypted else "no",
    }
    try:
        s["Pages"] = len(r.pages)
        box = r.pages[0].mediabox
        s["First page size"] = f"{float(box.width):.0f} × {float(box.height):.0f} pt"
        for k, v in (r.metadata or {}).items():
            s[str(k).lstrip("/")] = str(v)
    except Exception:
        s["Note"] = "Locked with a password, so details are limited."
    return {"summary": s}


# --------------------------------------------------------------------------- data
def _read_table(name, data, raw=False):
    kw = dict(dtype=str, keep_default_na=False) if raw else {}
    try:
        return pd.read_csv(io.BytesIO(data), sep=None, engine="python", **kw)
    except Exception:
        raise ToolError(f"“{name}” couldn’t be read as CSV/TSV.")


def _num(x):
    return f"{x:.6g}" if isinstance(x, (int, float)) else str(x)


def csv_analyze(files, o):
    name, data = files[0]
    df = _read_table(name, data)
    rows = []
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        first = s.dropna().iloc[0] if s.notna().any() else ""
        rows.append(
            [
                str(c),
                str(s.dtype),
                int(s.isna().sum()),
                int(s.nunique()),
                _num(s.min()) if numeric and s.notna().any() else "",
                _num(s.max()) if numeric and s.notna().any() else "",
                _num(s.mean()) if numeric and s.notna().any() else "",
                str(first)[:40],
            ]
        )
    summary = {
        "File": name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Duplicate rows": int(df.duplicated().sum()),
        "Missing cells": int(df.isna().sum().sum()),
    }
    return {
        "summary": summary,
        "table": {
            "columns": [
                "Column",
                "Type",
                "Missing",
                "Unique",
                "Min",
                "Max",
                "Mean",
                "Example",
            ],
            "rows": rows,
        },
    }


def csv_clean(files, o):
    name, data = files[0]
    df = _read_table(name, data, raw=True)
    before = len(df)
    if _bool(o.get("trim")):
        df = df.apply(lambda s: s.str.strip())
    if _bool(o.get("empty")):
        df = df[~(df == "").all(axis=1)]
    if _bool(o.get("dedupe")):
        df = df.drop_duplicates()
    out = df.to_csv(index=False).encode("utf-8")
    return File(out, f"{_stem(name)}-clean.csv", "text/csv; charset=utf-8")


def csv_to_json(files, o):
    name, data = files[0]
    df = _read_table(name, data)
    return File(
        df.to_json(orient="records", indent=2, force_ascii=False).encode("utf-8"),
        f"{_stem(name)}.json",
        "application/json",
    )


def json_to_csv(files, o):
    name, data = files[0]
    try:
        obj = json.loads(data.decode("utf-8-sig"))
        df = pd.json_normalize(obj if isinstance(obj, list) else [obj])
    except Exception:
        raise ToolError(f"“{name}” isn’t valid JSON (an array of objects works best).")
    return File(
        df.to_csv(index=False).encode("utf-8"),
        f"{_stem(name)}.csv",
        "text/csv; charset=utf-8",
    )


# --------------------------------------------------------------------------- files
def zip_create(files, o):
    return File(_zip(files), "archive.zip", "application/zip")


def zip_list(files, o):
    name, data = files[0]
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            rows = [
                [
                    i.filename,
                    f"{i.file_size:,}",
                    f"{i.compress_size:,}",
                    "%04d-%02d-%02d" % i.date_time[:3],
                ]
                for i in z.infolist()
            ]
    except zipfile.BadZipFile:
        raise ToolError(f"“{name}” isn’t a valid ZIP file.")
    return {
        "summary": {"File": name, "Entries": len(rows)},
        "table": {
            "columns": ["Name", "Size (bytes)", "Compressed", "Date"],
            "rows": rows,
        },
    }


MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF8", "GIF image"),
    (b"%PDF", "PDF document"),
    (b"PK\x03\x04", "ZIP archive (also DOCX/XLSX/PPTX/JAR/APK)"),
    (b"\x1f\x8b", "GZIP"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip"),
    (b"Rar!", "RAR archive"),
    (b"SQLite format 3", "SQLite database"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows executable"),
    (b"ID3", "MP3 audio"),
    (b"OggS", "Ogg media"),
    (b"fLaC", "FLAC audio"),
    (b"BM", "BMP image"),
]


def file_inspect(files, o):
    summary = {}
    for name, data in files:
        kind = next((label for sig, label in MAGIC if data.startswith(sig)), None)
        if not kind and data[:4] == b"RIFF":
            kind = {
                b"WEBP": "WebP image",
                b"WAVE": "WAV audio",
                b"AVI ": "AVI video",
            }.get(data[8:12], "RIFF container")
        if not kind and data[4:8] == b"ftyp":
            kind = "MP4/MOV (ISO media)"
        if not kind:
            try:
                data[:4096].decode("utf-8")
                kind = "Text (UTF-8)"
            except UnicodeDecodeError:
                kind = "Unknown binary"
        hexdump = " ".join(f"{b:02x}" for b in data[:32])
        summary[name] = (
            f"{kind} · {len(data):,} bytes · SHA-256 {hashlib.sha256(data).hexdigest()} · "
            f"MD5 {hashlib.md5(data).hexdigest()} · first bytes {hexdump}"
        )
    return {"summary": summary}


# --------------------------------------------------------------------------- tool registry
def F(key, label, type="text", default="", choices=None, placeholder=""):
    return dict(
        key=key,
        label=label,
        type=type,
        default=default,
        choices=choices or [],
        placeholder=placeholder,
    )


ACCEPT_ATTR = {
    "image": "image/*",
    "pdf": ".pdf,application/pdf",
    "csv": ".csv,.tsv,.txt,text/csv",
    "json": ".json,application/json",
    "zip": ".zip",
    "any": "",
}
TOOLS = []


def C(
    id,
    name,
    cat,
    desc,
    fn,
    inputs=1,
    fields=(),
    labels=None,
    live_empty=False,
    drop=None,
    ext="txt",
):
    """Browser tool: `fn` is a JS function body with (i, o, j, H) -> string. i/j = inputs, o = options."""
    TOOLS.append(
        dict(
            id=id,
            name=name,
            cat=cat,
            desc=desc,
            kind="client",
            fn=fn,
            inputs=inputs,
            fields=list(fields),
            labels=labels or ["Input", "Second input"],
            live_empty=live_empty,
            drop=drop or [],
            ext=ext,
        )
    )


def S(
    id, name, cat, desc, handler, accept="any", multiple=False, fields=(), cta="Process"
):
    """Server tool: `handler(files, opts)` returns File or a dict with 'summary' / 'table'."""
    TOOLS.append(
        dict(
            id=id,
            name=name,
            cat=cat,
            desc=desc,
            kind="server",
            handler=handler,
            accept=accept,
            accept_attr=ACCEPT_ATTR[accept],
            multiple=multiple,
            fields=list(fields),
            cta=cta,
        )
    )


CATEGORIES = [
    ("images", "Images", "Compress, convert, resize and clean photos."),
    ("pdf", "PDF", "Merge, split, trim, rotate and shrink PDFs."),
    ("data", "Data", "Profile, clean and convert CSV and JSON."),
    ("developer", "Developer", "Formatters, encoders, decoders and generators."),
    ("text", "Text", "Count, clean and reshape text."),
    ("utilities", "Utilities", "Converters and everyday calculators."),
    ("files", "Files", "Inspect and bundle files."),
    ("security", "Security", "Passwords, hashes and token checks."),
]

# ---- Images
S(
    "img-compress",
    "Image Compressor",
    "images",
    "Shrink images with automatic format selection; keeps the original when no smaller output is available.",
    img_compress,
    "image",
    True,
    [
        F("quality", "Quality (1–100)", "number", 80),
        F(
            "format",
            "Output format",
            "select",
            "auto",
            [
                ["auto", "Auto (smallest file)"],
                ["jpeg", "JPEG"],
                ["webp", "WebP"],
                ["png", "PNG"],
            ],
        ),
    ],
    "Compress",
)
S(
    "img-convert",
    "Image Converter",
    "images",
    "Convert between PNG, JPEG, WebP, GIF, BMP and TIFF.",
    img_convert,
    "image",
    True,
    [
        F(
            "format",
            "Convert to",
            "select",
            "webp",
            [
                ["png", "PNG"],
                ["jpeg", "JPEG"],
                ["webp", "WebP"],
                ["gif", "GIF"],
                ["bmp", "BMP"],
                ["tiff", "TIFF"],
            ],
        )
    ],
    "Convert",
)
S(
    "img-resize",
    "Image Resizer",
    "images",
    "Resize by pixels or percentage, with aspect lock.",
    img_resize,
    "image",
    True,
    [
        F(
            "mode",
            "Resize by",
            "select",
            "pixels",
            [["pixels", "Pixels"], ["percent", "Percent"]],
        ),
        F("width", "Width (px)", "number"),
        F("height", "Height (px)", "number"),
        F("keep", "Keep aspect ratio", "checkbox", True),
        F("percent", "Percent", "number", 50),
    ],
    "Resize",
)
S(
    "img-rotate",
    "Image Rotator",
    "images",
    "Rotate and flip images.",
    img_rotate,
    "image",
    True,
    [
        F(
            "angle",
            "Rotate clockwise",
            "select",
            "90",
            [["0", "0°"], ["90", "90°"], ["180", "180°"], ["270", "270°"]],
        ),
        F(
            "flip",
            "Flip",
            "select",
            "none",
            [["none", "None"], ["horizontal", "Horizontal"], ["vertical", "Vertical"]],
        ),
    ],
    "Apply",
)
S(
    "img-metadata",
    "Image Metadata",
    "images",
    "Inspect EXIF, camera and GPS data.",
    img_metadata,
    "image",
    True,
    cta="Inspect",
)
S(
    "img-strip",
    "Remove Image Metadata",
    "images",
    "Strip EXIF and GPS data from photos.",
    img_strip,
    "image",
    True,
    cta="Clean",
)
S(
    "images-to-pdf",
    "Image to PDF Converter",
    "images",
    "Combine one or more images into a PDF, in the order listed.",
    images_to_pdf,
    "image",
    True,
    cta="Create PDF",
)

# ---- PDF
S(
    "pdf-merge",
    "Merge PDF",
    "pdf",
    "Combine PDFs in the order listed.",
    pdf_merge,
    "pdf",
    True,
    cta="Merge",
)
S(
    "pdf-split",
    "Split PDF",
    "pdf",
    "Split by every page, every N pages, or custom ranges.",
    pdf_split,
    "pdf",
    False,
    [
        F(
            "mode",
            "Split",
            "select",
            "every",
            [
                ["every", "Every page"],
                ["chunk", "Every N pages"],
                ["ranges", "Custom ranges"],
            ],
        ),
        F("chunk", "N (for every N pages)", "number", 5),
        F("ranges", "Ranges (for custom)", "text", "", None, "1-3, 4-6"),
    ],
    "Split",
)
S(
    "pdf-extract",
    "Extract Pages",
    "pdf",
    "Keep only the pages you choose.",
    pdf_extract,
    "pdf",
    False,
    [F("pages", "Pages to keep", "text", "", None, "1-3, 5, 8-")],
    "Extract",
)
S(
    "pdf-delete",
    "Delete Pages",
    "pdf",
    "Remove unwanted pages.",
    pdf_delete,
    "pdf",
    False,
    [F("pages", "Pages to delete", "text", "", None, "2, 4-5")],
    "Delete",
)
S(
    "pdf-rotate",
    "Rotate Pages",
    "pdf",
    "Turn some or all pages.",
    pdf_rotate,
    "pdf",
    False,
    [
        F(
            "angle",
            "Rotate clockwise",
            "select",
            "90",
            [["90", "90°"], ["180", "180°"], ["270", "270°"]],
        ),
        F("pages", "Pages (blank = all)", "text", "", None, "1, 3-4"),
    ],
    "Rotate",
)
S(
    "pdf-compress",
    "Compress PDF",
    "pdf",
    "Lossless size reduction (streams and duplicate objects).",
    pdf_compress,
    "pdf",
    False,
    cta="Compress",
)
S(
    "pdf-unlock",
    "Unlock PDF",
    "pdf",
    "Remove a password you already know.",
    pdf_unlock,
    "pdf",
    False,
    [F("password", "Password", "text")],
    "Unlock",
)
S(
    "pdf-text",
    "PDF to Text",
    "pdf",
    "Extract the text of every page.",
    pdf_text,
    "pdf",
    False,
    cta="Extract text",
)
S(
    "pdf-info",
    "PDF Info",
    "pdf",
    "Page count, size and document properties.",
    pdf_info,
    "pdf",
    False,
    cta="Inspect",
)

# ---- Data
S(
    "csv-analyzer",
    "CSV Analyzer",
    "data",
    "Column types, missing values, uniques and basic stats.",
    csv_analyze,
    "csv",
    False,
    cta="Analyze",
)
S(
    "csv-cleaner",
    "CSV Cleaner",
    "data",
    "Trim cells, drop empty rows, remove duplicates.",
    csv_clean,
    "csv",
    False,
    [
        F("trim", "Trim whitespace", "checkbox", True),
        F("empty", "Drop empty rows", "checkbox", True),
        F("dedupe", "Remove duplicate rows", "checkbox", True),
    ],
    "Clean",
)
S(
    "csv-to-json",
    "CSV to JSON",
    "data",
    "Convert a CSV/TSV table to a JSON array.",
    csv_to_json,
    "csv",
    False,
    cta="Convert",
)
S(
    "json-to-csv",
    "JSON to CSV",
    "data",
    "Flatten a JSON array of objects into CSV.",
    json_to_csv,
    "json",
    False,
    cta="Convert",
)

# ---- Developer (run in the browser)
C(
    "json-formatter",
    "JSON Formatter",
    "developer",
    "Format, minify and validate JSON.",
    r"""
const v = JSON.parse(i); const s = o.sort ? H.sortKeys(v) : v;
return o.mode === 'minify' ? JSON.stringify(s) : JSON.stringify(s, null, o.indent === 'tab' ? '\t' : Number(o.indent));
""",
    fields=[
        F(
            "mode",
            "Mode",
            "select",
            "format",
            [["format", "Format"], ["minify", "Minify"]],
        ),
        F(
            "indent",
            "Indent",
            "select",
            "2",
            [["2", "2 spaces"], ["4", "4 spaces"], ["tab", "Tab"]],
        ),
        F("sort", "Sort keys", "checkbox", False),
    ],
    drop=["json"],
    ext="json",
)
C(
    "base64",
    "Base64 Encoder / Decoder",
    "developer",
    "Encode or decode Base64 text (UTF-8 safe).",
    "return o.mode === 'encode' ? H.b64enc(i) : H.b64dec(i.trim());",
    fields=[
        F(
            "mode",
            "Mode",
            "select",
            "encode",
            [["encode", "Encode"], ["decode", "Decode"]],
        )
    ],
)
C(
    "url-codec",
    "URL Encoder / Decoder",
    "developer",
    "Percent-encode or decode text and URLs.",
    r"""
if (o.mode === 'component') return encodeURIComponent(i);
if (o.mode === 'full') return encodeURI(i);
return decodeURIComponent(i.replace(/\+/g, ' '));
""",
    fields=[
        F(
            "mode",
            "Mode",
            "select",
            "component",
            [
                ["component", "Encode (component)"],
                ["full", "Encode (full URL)"],
                ["decode", "Decode"],
            ],
        )
    ],
)
C(
    "html-entities",
    "HTML Entities",
    "developer",
    "Escape text as HTML entities, or turn entities back into text.",
    r"""
if (o.mode === 'encode') return i.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const t = document.createElement('textarea'); t.innerHTML = i; return t.value;
""",
    fields=[
        F(
            "mode",
            "Mode",
            "select",
            "encode",
            [["encode", "Escape"], ["decode", "Unescape"]],
        )
    ],
)
C(
    "uuid-generator",
    "UUID Generator",
    "developer",
    "Random version 4 UUIDs.",
    r"""
const n = Math.min(Math.max(+o.count || 1, 1), 500);
return Array.from({length: n}, () => crypto.randomUUID()).join('\n');
""",
    inputs=0,
    fields=[F("count", "How many", "number", 5)],
    live_empty=True,
)
C(
    "timestamp-converter",
    "Timestamp Converter",
    "developer",
    "Unix time, ISO 8601 and time zones. Leave empty for now.",
    r"""
const s = i.trim(); let d;
if (!s) d = new Date();
else if (/^-?\d+(\.\d+)?$/.test(s)) { const n = Number(s); d = new Date(Math.abs(n) < 1e11 ? n * 1000 : n); }
else d = new Date(s);
if (isNaN(d)) throw new Error('Could not read that as a date or Unix timestamp.');
return ['Unix (s):  ' + Math.floor(d / 1000), 'Unix (ms): ' + d.getTime(), 'ISO 8601:  ' + d.toISOString(),
        'UTC:       ' + d.toUTCString(), 'Local:     ' + d.toString(), 'Zone:      ' + Intl.DateTimeFormat().resolvedOptions().timeZone].join('\n');
""",
    live_empty=True,
    labels=["Unix timestamp or date"],
)
C(
    "regex-tester",
    "Regex Tester",
    "developer",
    "Live matches and capture groups.",
    r"""
if (!o.pattern) return '';
const flags = o.flags.includes('g') ? o.flags : o.flags + 'g';
const re = new RegExp(o.pattern, flags); const out = []; let m, n = 0;
while ((m = re.exec(i)) && n < 500) {
  n++;
  out.push('#' + n + ' @' + m.index + ': ' + JSON.stringify(m[0]) + (m.length > 1 ? '   groups: ' + m.slice(1).map(g => JSON.stringify(g)).join(', ') : ''));
  if (m[0] === '') re.lastIndex++;
}
return out.length ? out.length + ' match' + (out.length > 1 ? 'es' : '') + '\n' + out.join('\n') : 'No matches';
""",
    fields=[
        F("pattern", "Pattern", "text", "", None, "\\d{4}-\\d{2}"),
        F("flags", "Flags", "text", "g"),
    ],
    labels=["Text to test"],
)
C(
    "diff-checker",
    "Diff Checker",
    "developer",
    "Compare two texts line by line.",
    r"""
const a = i.split('\n'), b = j.split('\n'), n = a.length, m = b.length;
if (n * m > 4e6) throw new Error('Those texts are too long to compare in the browser.');
const dp = Array.from({length: n + 1}, () => new Uint32Array(m + 1));
for (let x = n - 1; x >= 0; x--) for (let y = m - 1; y >= 0; y--)
  dp[x][y] = a[x] === b[y] ? dp[x+1][y+1] + 1 : Math.max(dp[x+1][y], dp[x][y+1]);
let x = 0, y = 0, add = 0, del = 0; const out = [];
while (x < n && y < m) {
  if (a[x] === b[y]) { out.push('  ' + a[x]); x++; y++; }
  else if (dp[x+1][y] >= dp[x][y+1]) { out.push('- ' + a[x]); x++; del++; }
  else { out.push('+ ' + b[y]); y++; add++; }
}
while (x < n) { out.push('- ' + a[x++]); del++; }
while (y < m) { out.push('+ ' + b[y++]); add++; }
return '+' + add + ' added, -' + del + ' removed\n\n' + out.join('\n');
""",
    inputs=2,
    labels=["Original", "Changed"],
    live_empty=True,
)

# ---- Text
C(
    "word-counter",
    "Word Counter",
    "text",
    "Words, characters, sentences and reading time.",
    r"""
const words = (i.trim().match(/\S+/g) || []).length;
const chars = [...i].length, nos = [...i.replace(/\s/g, '')].length;
const sent = (i.match(/[^.!?]+[.!?]+/g) || []).length || (i.trim() ? 1 : 0);
const para = i.split(/\n\s*\n/).filter(s => s.trim()).length;
const t = w => w < 1 ? 'under a minute' : Math.ceil(w) + ' min';
return ['Words: ' + words, 'Characters: ' + chars, 'Characters (no spaces): ' + nos, 'Sentences: ' + sent,
        'Paragraphs: ' + para, 'Reading time: ' + t(words / 230), 'Speaking time: ' + t(words / 130)].join('\n');
""",
    drop=["text"],
    live_empty=True,
)
C(
    "text-cleaner",
    "Text Cleaner",
    "text",
    "Trim, dedupe, sort and tidy lines.",
    r"""
let L = i.split('\n');
if (o.trim) L = L.map(s => s.trim());
if (o.collapse) L = L.map(s => s.replace(/\s+/g, ' '));
if (o.empty) L = L.filter(s => s.length);
if (o.dedupe) L = [...new Set(L)];
if (o.sort === 'az') L.sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
if (o.sort === 'za') L.sort((a, b) => b.localeCompare(a, undefined, {numeric: true}));
if (o.sort === 'len') L.sort((a, b) => a.length - b.length);
if (o.reverse) L.reverse();
return L.join('\n');
""",
    fields=[
        F("trim", "Trim lines", "checkbox", True),
        F("collapse", "Collapse spaces", "checkbox", False),
        F("empty", "Remove empty lines", "checkbox", True),
        F("dedupe", "Remove duplicates", "checkbox", False),
        F(
            "sort",
            "Sort",
            "select",
            "none",
            [["none", "None"], ["az", "A → Z"], ["za", "Z → A"], ["len", "By length"]],
        ),
        F("reverse", "Reverse order", "checkbox", False),
    ],
    drop=["text"],
)
C(
    "case-converter",
    "Case Converter",
    "text",
    "UPPER, lower, Title, camelCase, snake_case and more.",
    r"""
const words = i.replace(/([a-z0-9])([A-Z])/g, '$1 $2').split(/[^A-Za-z0-9]+/).filter(Boolean).map(w => w.toLowerCase());
const cap = w => w.charAt(0).toUpperCase() + w.slice(1);
switch (o.style) {
  case 'upper': return i.toUpperCase();
  case 'lower': return i.toLowerCase();
  case 'title': return i.toLowerCase().replace(/\b\w/g, c => c.toUpperCase());
  case 'sentence': return i.toLowerCase().replace(/(^\s*|[.!?]\s+)([a-z])/g, (m, a, b) => a + b.toUpperCase());
  case 'camel': return words.map((w, k) => k ? cap(w) : w).join('');
  case 'pascal': return words.map(cap).join('');
  case 'snake': return words.join('_');
  case 'kebab': return words.join('-');
  case 'constant': return words.join('_').toUpperCase();
}
return i;
""",
    fields=[
        F(
            "style",
            "Style",
            "select",
            "title",
            [
                ["upper", "UPPER CASE"],
                ["lower", "lower case"],
                ["title", "Title Case"],
                ["sentence", "Sentence case"],
                ["camel", "camelCase"],
                ["pascal", "PascalCase"],
                ["snake", "snake_case"],
                ["kebab", "kebab-case"],
                ["constant", "CONSTANT_CASE"],
            ],
        )
    ],
)

# ---- Security
C(
    "password-generator",
    "Password Generator",
    "security",
    "Strong random passwords with an entropy estimate.",
    r"""
const sets = [];
if (o.lower) sets.push('abcdefghijkmnopqrstuvwxyz'); if (o.upper) sets.push('ABCDEFGHJKLMNPQRSTUVWXYZ');
if (o.digits) sets.push('23456789'); if (o.symbols) sets.push('!@#$%^&*()-_=+[]{};:,.?');
if (!sets.length) throw new Error('Pick at least one character type.');
const all = sets.join(''), len = Math.min(Math.max(+o.length || 16, sets.length), 128), count = Math.min(Math.max(+o.count || 1, 1), 50);
const rnd = n => { const b = new Uint32Array(1), lim = Math.floor(2 ** 32 / n) * n; let x; do { crypto.getRandomValues(b); x = b[0]; } while (x >= lim); return x % n; };
const out = [];
for (let c = 0; c < count; c++) {
  const ch = sets.map(s => s[rnd(s.length)]);
  while (ch.length < len) ch.push(all[rnd(all.length)]);
  for (let k = ch.length - 1; k > 0; k--) { const r = rnd(k + 1); [ch[k], ch[r]] = [ch[r], ch[k]]; }
  out.push(ch.join(''));
}
return out.join('\n') + '\n\n≈ ' + Math.round(len * Math.log2(all.length)) + ' bits of entropy per password';
""",
    inputs=0,
    fields=[
        F("length", "Length", "number", 20),
        F("count", "How many", "number", 3),
        F("lower", "a–z", "checkbox", True),
        F("upper", "A–Z", "checkbox", True),
        F("digits", "0–9", "checkbox", True),
        F("symbols", "Symbols", "checkbox", True),
    ],
    live_empty=True,
)
C(
    "hash-generator",
    "Hash Generator",
    "security",
    "SHA-1, SHA-256, SHA-384 and SHA-512 of any text.",
    r"""
const d = await crypto.subtle.digest(o.algo, new TextEncoder().encode(i));
return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, '0')).join('');
""",
    fields=[
        F(
            "algo",
            "Algorithm",
            "select",
            "SHA-256",
            ["SHA-1", "SHA-256", "SHA-384", "SHA-512"],
        )
    ],
)
C(
    "jwt-decoder",
    "JWT Decoder",
    "security",
    "Read a token's header and claims. Does not verify the signature.",
    r"""
const p = i.trim().split('.');
if (p.length < 2) throw new Error('A JWT has three parts separated by dots.');
const dec = s => JSON.parse(H.b64dec(s.replace(/-/g, '+').replace(/_/g, '/')));
const h = dec(p[0]), c = dec(p[1]);
const exp = c.exp ? '\n\nExpires: ' + new Date(c.exp * 1000).toISOString() + (c.exp * 1000 < Date.now() ? ' (expired)' : ' (still valid)') : '';
return 'Header\n' + JSON.stringify(h, null, 2) + '\n\nPayload\n' + JSON.stringify(c, null, 2) + exp;
""",
)


# ---- Utilities
def _unit_tool(id, name, desc, units):
    units_json = json.dumps(units)
    C(
        id,
        name,
        "utilities",
        desc,
        "const U = " + units_json + r"""; const v = Number(o.value);
if (o.value === '' || isNaN(v)) throw new Error('Enter a number.');
const r = v * U[o.from] / U[o.to];
return v + ' ' + o.from + ' = ' + (+r.toPrecision(10)) + ' ' + o.to;""",
        inputs=0,
        fields=[
            F("value", "Value", "number", 1),
            F("from", "From", "select", list(units)[0], list(units)),
            F("to", "To", "select", list(units)[1], list(units)),
        ],
        live_empty=True,
    )


_unit_tool(
    "unit-length",
    "Length Converter",
    "Metres, feet, miles and more.",
    {
        "m": 1,
        "km": 1000,
        "cm": 0.01,
        "mm": 0.001,
        "mi": 1609.344,
        "yd": 0.9144,
        "ft": 0.3048,
        "in": 0.0254,
    },
)
_unit_tool(
    "unit-weight",
    "Weight Converter",
    "Kilograms, pounds, ounces and more.",
    {
        "kg": 1,
        "g": 0.001,
        "mg": 1e-6,
        "lb": 0.45359237,
        "oz": 0.028349523125,
        "tonne": 1000,
    },
)
_unit_tool(
    "unit-data",
    "Data Size Converter",
    "Bytes to terabytes (1 KB = 1024 B).",
    {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4},
)
_unit_tool(
    "unit-speed",
    "Speed Converter",
    "m/s, km/h, mph and knots.",
    {"m/s": 1, "km/h": 1 / 3.6, "mph": 0.44704, "knot": 0.514444},
)
C(
    "unit-temperature",
    "Temperature Converter",
    "utilities",
    "Celsius, Fahrenheit and Kelvin.",
    r"""
const v = Number(o.value); if (o.value === '' || isNaN(v)) throw new Error('Enter a number.');
const toC = {C: x => x, F: x => (x - 32) * 5 / 9, K: x => x - 273.15}[o.from](v);
const r = {C: x => x, F: x => x * 9 / 5 + 32, K: x => x + 273.15}[o.to](toC);
return v + '°' + o.from + ' = ' + (+r.toPrecision(10)) + '°' + o.to;
""",
    inputs=0,
    fields=[
        F("value", "Value", "number", 20),
        F("from", "From", "select", "C", ["C", "F", "K"]),
        F("to", "To", "select", "F", ["C", "F", "K"]),
    ],
    live_empty=True,
)
C(
    "color-tools",
    "Color Converter",
    "utilities",
    "Convert HEX and RGB to HEX, RGB and HSL.",
    r"""
const s = i.trim(); if (!s) return ''; let r, g, b, m;
if ((m = s.match(/^#?([0-9a-f]{3}|[0-9a-f]{6})$/i))) {
  let h = m[1]; if (h.length === 3) h = [...h].map(c => c + c).join('');
  r = parseInt(h.slice(0, 2), 16); g = parseInt(h.slice(2, 4), 16); b = parseInt(h.slice(4, 6), 16);
} else if ((m = s.match(/^rgb\(?\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)\s*\)?$/i))) { r = +m[1]; g = +m[2]; b = +m[3]; }
else throw new Error('Use a HEX value like #2457ff or rgb(36, 87, 255).');
if ([r, g, b].some(x => x > 255)) throw new Error('RGB values go from 0 to 255.');
const rr = r / 255, gg = g / 255, bb = b / 255, mx = Math.max(rr, gg, bb), mn = Math.min(rr, gg, bb), d = mx - mn, l = (mx + mn) / 2;
const sat = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1)); let h = 0;
if (d) { h = mx === rr ? ((gg - bb) / d) % 6 : mx === gg ? (bb - rr) / d + 2 : (rr - gg) / d + 4; h *= 60; if (h < 0) h += 360; }
return 'HEX  #' + [r, g, b].map(x => x.toString(16).padStart(2, '0')).join('') + '\nRGB  rgb(' + r + ', ' + g + ', ' + b + ')\nHSL  hsl(' + Math.round(h) + ', ' + Math.round(sat * 100) + '%, ' + Math.round(l * 100) + '%)';
""",
    labels=["HEX or RGB color"],
)
C(
    "compound-interest",
    "Compound Interest",
    "utilities",
    "Growth with monthly contributions, year by year.",
    r"""
let bal = +o.principal || 0, total = bal; const mr = (+o.rate || 0) / 100 / 12, mo = +o.monthly || 0;
const rows = ['Year  Contributed   Balance'];
for (let y = 1; y <= Math.min(+o.years || 1, 100); y++) {
  for (let k = 0; k < 12; k++) { bal = bal * (1 + mr) + mo; total += mo; }
  rows.push(String(y).padEnd(6) + total.toFixed(2).padEnd(14) + bal.toFixed(2));
}
return rows.join('\n') + '\n\nInterest earned: ' + (bal - total).toFixed(2);
""",
    inputs=0,
    fields=[
        F("principal", "Starting amount", "number", 1000),
        F("monthly", "Monthly contribution", "number", 100),
        F("rate", "Annual rate (%)", "number", 7),
        F("years", "Years", "number", 10),
    ],
    live_empty=True,
)
C(
    "aspect-ratio",
    "Aspect Ratio Calculator",
    "utilities",
    "Simplify a ratio and scale it to a new width.",
    r"""
const w = Math.round(+o.width), h = Math.round(+o.height); if (!w || !h) return '';
const g = (a, b) => b ? g(b, a % b) : a, d = g(w, h);
let out = 'Ratio: ' + (w / d) + ':' + (h / d) + '\nDecimal: ' + (w / h).toFixed(4);
if (+o.newWidth) out += '\nAt width ' + o.newWidth + ': height ' + Math.round(o.newWidth * h / w);
return out;
""",
    inputs=0,
    fields=[
        F("width", "Width", "number", 1920),
        F("height", "Height", "number", 1080),
        F("newWidth", "Scale to width", "number", 1280),
    ],
    live_empty=True,
)

# ---- Files
S(
    "file-inspector",
    "File Inspector",
    "files",
    "Detect a file's real type by its contents, with size and hashes.",
    file_inspect,
    "any",
    True,
    cta="Inspect",
)
S(
    "zip-create",
    "ZIP Creator",
    "files",
    "Bundle files into a ZIP.",
    zip_create,
    "any",
    True,
    cta="Create ZIP",
)
S(
    "zip-list",
    "ZIP Viewer",
    "files",
    "See what's inside a ZIP without extracting it.",
    zip_list,
    "zip",
    False,
    cta="List contents",
)

TOOL_INDEX = {t["id"]: t for t in TOOLS}
QUICK = [
    "img-compress",
    "img-convert",
    "images-to-pdf",
    "pdf-merge",
    "pdf-split",
    "csv-analyzer",
    "json-formatter",
    "password-generator",
    "word-counter",
    "unit-length",
    "file-inspector",
]


def public_tools():
    keep = (
        "id",
        "name",
        "cat",
        "desc",
        "kind",
        "fn",
        "inputs",
        "fields",
        "labels",
        "live_empty",
        "drop",
        "ext",
        "accept",
        "accept_attr",
        "multiple",
        "cta",
    )
    return [{k: t[k] for k in keep if k in t} for t in TOOLS]


# --------------------------------------------------------------------------- front end
CSS = r"""
:root{--bg:#eef1f6;--panel:#ffffff;--panel2:#f7f9fc;--ink:#0e1a2b;--muted:#566680;--line:#d9e0ea;--accent:#2457ff;--accent2:#7c3aed;--on:#ffffff;--soft:#e4ebff;--bad:#c62f3b;--ok:#0a8f6a;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0b1220;--panel:#121b2e;--panel2:#17223a;--ink:#e8eefb;--muted:#93a3bd;--line:#22304a;--accent:#7b97ff;--accent2:#a78bfa;--on:#08112a;--soft:#1b2a55;--bad:#ff7a85;--ok:#3fd6a5}}
:root[data-theme="dark"]{--bg:#0b1220;--panel:#121b2e;--panel2:#17223a;--ink:#e8eefb;--muted:#93a3bd;--line:#22304a;--accent:#7b97ff;--accent2:#a78bfa;--on:#08112a;--soft:#1b2a55;--bad:#ff7a85;--ok:#3fd6a5;color-scheme:dark}
:root[data-theme="light"]{--bg:#eef1f6;--panel:#ffffff;--panel2:#f7f9fc;--ink:#0e1a2b;--muted:#566680;--line:#d9e0ea;--accent:#2457ff;--accent2:#7c3aed;--on:#ffffff;--soft:#e4ebff;--bad:#c62f3b;--ok:#0a8f6a;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Avenir Next","Segoe UI",system-ui,sans-serif;display:grid;grid-template-columns:252px 1fr;min-height:100vh;transition:background .3s ease,color .25s ease}
a{color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.side{position:sticky;top:0;height:100vh;overflow:auto;padding:20px 14px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;transition:background .3s ease,border-color .3s ease}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;letter-spacing:-.03em;text-decoration:none;margin:0 6px 18px}
.mark{width:26px;height:26px;border-radius:8px;background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 4px 12px -4px var(--accent),inset -6px -6px 0 rgba(255,255,255,.26);position:relative;flex:none}
.mark::after{content:"";position:absolute;inset:6px;border-radius:3px;border:2px solid rgba(255,255,255,.75);transition:transform .5s}
.sbtn{width:100%;display:flex;justify-content:space-between;align-items:center;padding:9px 12px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--muted);font:inherit;cursor:pointer;margin-bottom:14px;transition:border-color .2s,box-shadow .2s,transform .15s}
.sbtn:hover{border-color:var(--accent);color:var(--ink);box-shadow:0 6px 18px -10px var(--accent)}
kbd{font:12px ui-monospace,monospace;padding:1px 6px;border:1px solid var(--line);border-radius:5px;background:var(--panel)}
nav{display:flex;flex-direction:column;gap:2px}
nav a{display:flex;justify-content:space-between;padding:7px 12px;border-radius:9px;text-decoration:none;color:var(--muted);position:relative;overflow:hidden;transition:background .18s,color .18s,transform .15s}
nav a:hover{background:var(--bg);color:var(--ink);transform:translateX(3px)}
nav a.on{background:var(--soft);color:var(--ink);font-weight:600}
nav small{opacity:.7}
nav hr{border:0;border-top:1px solid var(--line);margin:10px 6px}
main{padding:34px clamp(16px,4vw,52px) 90px;max-width:1160px;width:100%}
h1{font-size:clamp(30px,4.6vw,50px);line-height:1.05;letter-spacing:-.04em;font-weight:800;margin:0 0 10px}
h2{font-size:20px;letter-spacing:-.02em;margin:38px 0 4px}
.lede{color:var(--muted);max-width:60ch;margin:0 0 22px}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.row a{color:var(--accent);text-decoration:none;font-weight:600;white-space:nowrap}
.sub{color:var(--muted);margin:0 0 14px}
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;text-align:center;min-height:200px;padding:28px;border:2px dashed var(--accent);border-radius:18px;background:var(--panel);cursor:pointer;position:relative;overflow:hidden;transition:background .2s,border-color .2s}
.drop b{font-size:22px;letter-spacing:-.02em}
.drop span{color:var(--muted)}
.drop.over{background:var(--soft)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 0}
.chip{padding:7px 14px;border-radius:999px;border:1px solid var(--line);background:var(--panel);text-decoration:none;font-weight:600;font-size:14px;cursor:pointer;color:var(--ink);font-family:inherit;position:relative;overflow:hidden}
.chip:hover{border-color:var(--accent)}
.chip.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));border-color:transparent;color:var(--on)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:13px}
.card{position:relative;padding:15px 16px;background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden}
.card:hover{border-color:hsl(var(--h,228) 80% 58%)}
.card a{font-weight:700;text-decoration:none;letter-spacing:-.01em}
.card a::after{content:"";position:absolute;inset:0}
.card p{margin:3px 0 0;color:var(--muted);font-size:14px}
.card .cat{display:inline-block;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;padding:2px 8px;border-radius:999px;margin-bottom:4px;background:hsl(var(--h,228) 85% 94%);color:hsl(var(--h,228) 72% 38%)}
.star{position:absolute;top:8px;right:8px;z-index:2;border:0;background:none;color:var(--muted);font-size:18px;cursor:pointer;padding:4px 7px;border-radius:8px;transition:transform .2s,background .2s,color .2s}
.star[aria-pressed=true]{color:#f59e0b}
.star:hover{background:var(--bg)}
.crumb{color:var(--muted);text-decoration:none;font-size:14px;display:inline-flex;align-items:center;gap:4px;transition:color .15s,transform .15s}
.crumb:hover{color:var(--accent);transform:translateX(-2px)}
.opts{display:flex;flex-wrap:wrap;gap:12px 16px;margin:18px 0}
.f{display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--muted);min-width:130px}
.f.chk{flex-direction:row;align-items:center;gap:8px;color:var(--ink);font-size:14px;min-width:0;padding-top:18px;cursor:pointer}
input[type=text],input[type=number],input[type=password],input[type=search],select,textarea{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:9px 11px;width:100%;transition:border-color .18s,box-shadow .18s}
input:focus,select:focus,textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent);outline:none}
textarea{font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;min-height:260px;resize:vertical}
.io{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.io.three{grid-template-columns:1fr 1fr 1fr}
.io.single{grid-template-columns:1fr}
@media(max-width:900px){.io,.io.three{grid-template-columns:1fr}}
.pane label{display:flex;justify-content:space-between;align-items:center;font-size:13px;color:var(--muted);margin-bottom:5px}
.out{white-space:pre-wrap;word-break:break-word;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-height:260px;font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;transition:border-color .2s,background .25s}
.out.err{color:var(--bad);border-color:var(--bad)}
.bar{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.btn{font:inherit;font-weight:700;padding:9px 16px;border-radius:10px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;gap:6px;position:relative;overflow:hidden}
.btn.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));border-color:transparent;color:var(--on)}
.btn:disabled{opacity:.55;cursor:wait}
.files{list-style:none;padding:0;margin:14px 0 0;display:grid;gap:6px}
.files li{display:flex;align-items:center;gap:10px;padding:8px 12px;background:var(--panel);border:1px solid var(--line);border-radius:10px}
.files li span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.files small{color:var(--muted)}
.files button{border:0;background:none;color:var(--muted);cursor:pointer;font-size:16px;padding:2px 6px;border-radius:6px}
.files button:hover{background:var(--bg);color:var(--ink)}
.result{margin-top:22px;padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:14px}
.result.err{border-color:var(--bad);color:var(--bad)}
.result img,.result iframe{max-width:100%;max-height:420px;margin-top:12px;border-radius:10px;border:1px solid var(--line)}
.result iframe{width:100%;height:420px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:0}
dt{color:var(--muted)}
dd{margin:0;word-break:break-word}
.tablewrap{overflow:auto;margin-top:14px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
td:last-child{white-space:normal}
th{color:var(--muted);font-weight:600}
.empty{padding:22px;border:1px dashed var(--line);border-radius:14px;color:var(--muted);background:var(--panel)}
#pal{position:fixed;inset:0;background:rgba(5,10,20,.55);display:flex;justify-content:center;align-items:flex-start;padding-top:12vh;z-index:50}
#pal[hidden]{display:none}
.pbox{width:min(560px,92vw);background:var(--panel);border:1px solid var(--line);border-radius:16px;overflow:hidden}
.pbox input{border:0;border-bottom:1px solid var(--line);border-radius:0;padding:14px 16px;font-size:16px;box-shadow:none}
.pbox ul{list-style:none;margin:0;padding:6px;max-height:50vh;overflow:auto}
.pbox li a{display:flex;justify-content:space-between;gap:12px;padding:9px 12px;border-radius:8px;text-decoration:none}
.pbox li a.on{background:var(--soft)}
.pbox li small{color:var(--muted)}
@media(max-width:820px){body{grid-template-columns:1fr}.side{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}nav{flex-direction:row;overflow:auto;gap:6px}nav a{white-space:nowrap}nav a small,nav hr{display:none}}
"""

# ---- Enhancements: extra graphics, animations, colours & interactive UI
EXTRA_CSS = r"""
/* ===================== PocketKit enhancements ===================== */
@view-transition{navigation:auto}
main{position:relative}
main>*:not(.hero-bg){position:relative;z-index:1}

/* scroll progress */
#sp{position:fixed;top:0;left:0;right:0;height:3.5px;background:linear-gradient(90deg,var(--accent),var(--accent2),#f43f5e,#f59e0b);background-size:200% 100%;transform:scaleX(var(--p,0));transform-origin:left;z-index:60;pointer-events:none;animation:gradshift 6s linear infinite}
@keyframes gradshift{0%{background-position:0% 50%}100%{background-position:200% 50%}}

/* sidebar theme & colour studio */
.theme-box{margin-top:auto;padding-top:14px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:10px}
.theme-row{display:flex;align-items:center;justify-content:space-between;gap:6px}
.theme-label{font-size:12px;font-weight:700;color:var(--muted);letter-spacing:.03em;text-transform:uppercase}
.mode-pills{display:inline-flex;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:2px;gap:2px}
.mode-pills button{border:0;background:transparent;color:var(--muted);font:inherit;font-size:12px;font-weight:600;padding:4px 8px;border-radius:6px;cursor:pointer;transition:background .18s,color .18s}
.mode-pills button.on{background:var(--panel);color:var(--ink);box-shadow:0 1px 4px rgba(0,0,0,.1)}
.swatches{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.swatch{width:22px;height:22px;border-radius:50%;border:2px solid transparent;cursor:pointer;padding:0;transition:transform .18s,box-shadow .18s,border-color .18s;position:relative}
.swatch:hover{transform:scale(1.18)}
.swatch.on{border-color:var(--ink);transform:scale(1.14);box-shadow:0 0 0 2px var(--panel) inset}
@media(max-width:820px){.theme-box{margin-top:12px;flex-direction:row;flex-wrap:wrap;align-items:center;justify-content:space-between}}

/* hero background */
.hero-bg{position:absolute;left:0;right:0;top:0;height:600px;z-index:0;pointer-events:none;overflow:hidden;
  -webkit-mask-image:linear-gradient(#000 58%,transparent);mask-image:linear-gradient(#000 58%,transparent)}
.hero-bg canvas{position:absolute;inset:0;width:100%;height:100%}
.hero-bg::before,.hero-bg::after,.hero-orb{content:"";position:absolute;border-radius:50%;filter:blur(46px);opacity:.9}
.hero-bg::before{width:480px;height:480px;left:-120px;top:-160px;background:radial-gradient(circle,color-mix(in srgb,var(--accent) 34%,transparent),transparent 66%)}
.hero-bg::after{width:460px;height:460px;right:-100px;top:-60px;background:radial-gradient(circle,hsl(335 95% 65% / .26),transparent 66%)}
.hero-orb{width:340px;height:340px;left:42%;top:40px;background:radial-gradient(circle,color-mix(in srgb,var(--accent2) 24%,transparent),transparent 68%);animation:drift 18s ease-in-out infinite alternate}
.hero-hint{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--accent);background:var(--soft);padding:4px 11px;border-radius:999px;margin-bottom:10px;border:1px solid color-mix(in srgb,var(--accent) 25%,transparent)}
.hero-hint .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.8s ease-in-out infinite}
@keyframes pulse{0%,100%{transform:scale(1);opacity:1}50%{transform:scale(1.55);opacity:.45}}

/* headline & gradient text */
h1 .w{display:inline-block}
h1 .w.hl{background:linear-gradient(135deg,var(--accent),var(--accent2),#f43f5e);-webkit-background-clip:text;background-clip:text;color:transparent}
@keyframes rise{from{opacity:0;transform:translateY(.55em);filter:blur(6px)}to{opacity:1;transform:none;filter:none}}
@keyframes drift{from{transform:translate(0,0) scale(1)}to{transform:translate(60px,40px) scale(1.18)}}
.cnt{font-variant-numeric:tabular-nums;font-weight:700;color:var(--accent)}

/* home interactive toolbar & category filter pills */
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:18px 0 8px}
.filter-wrap{position:relative;flex:1;min-width:220px;max-width:380px}
.filter-wrap input{padding-left:36px;background:var(--panel);border-radius:999px}
.filter-wrap svg{position:absolute;left:12px;top:50%;transform:translateY(-50%);width:16px;height:16px;stroke:var(--muted);fill:none;stroke-width:2;pointer-events:none}
.cat-pills{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0 18px}
.cpill{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--muted);font:inherit;font-size:13px;font-weight:600;cursor:pointer;transition:transform .16s,border-color .18s,background .18s,color .18s,box-shadow .18s}
.cpill:hover{transform:translateY(-2px);color:var(--ink);border-color:hsl(var(--h,228) 78% 55%)}
.cpill.on{background:hsl(var(--h,228) 90% 93%);border-color:hsl(var(--h,228) 78% 55%);color:hsl(var(--h,228) 72% 36%);box-shadow:0 6px 16px -10px hsl(var(--h,228) 85% 45% / .7)}
.cpill .cdot{width:8px;height:8px;border-radius:50%;background:hsl(var(--h,228) 85% 54%)}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]) .cpill.on{background:hsl(var(--h,228) 45% 22%);color:hsl(var(--h,228) 90% 80%)}}
:root[data-theme="dark"] .cpill.on{background:hsl(var(--h,228) 45% 22%);color:hsl(var(--h,228) 90% 80%)}

/* category banner on /c/<cat>/ */
.cat-banner{position:relative;overflow:hidden;padding:24px 26px;border-radius:18px;margin-bottom:22px;border:1px solid hsl(var(--h,228) 65% 84%);background:linear-gradient(135deg,hsl(var(--h,228) 95% 96%),hsl(var(--h2,260) 90% 94%))}
.cat-banner::after{content:"";position:absolute;right:-30px;top:-40px;width:200px;height:200px;border-radius:50%;background:radial-gradient(circle,hsl(var(--h,228) 90% 62% / .25),transparent 68%);pointer-events:none}
.cat-banner h1{margin:0 0 6px}
.cat-banner .lede{margin:0}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]) .cat-banner{border-color:hsl(var(--h,228) 45% 26%);background:linear-gradient(135deg,hsl(var(--h,228) 38% 17%),hsl(var(--h2,260) 36% 14%))}}
:root[data-theme="dark"] .cat-banner{border-color:hsl(var(--h,228) 45% 26%);background:linear-gradient(135deg,hsl(var(--h,228) 38% 17%),hsl(var(--h2,260) 36% 14%))}

/* icons & colours */
.ico{display:inline-grid;place-items:center;flex:none;width:38px;height:38px;border-radius:12px;
  background:linear-gradient(135deg,hsl(var(--h,228) 92% 94%),hsl(var(--h,228) 88% 87%));color:hsl(var(--h,228) 72% 40%);transition:transform .28s cubic-bezier(.2,.8,.2,1),box-shadow .25s}
.ico svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
@media(prefers-color-scheme:dark){
  :root:not([data-theme="light"]) .ico{background:linear-gradient(135deg,hsl(var(--h,228) 42% 24%),hsl(var(--h,228) 38% 18%));color:hsl(var(--h,228) 92% 78%)}
  :root:not([data-theme="light"]) .card .cat{background:hsl(var(--h,228) 42% 22%);color:hsl(var(--h,228) 90% 78%)}
}
:root[data-theme="dark"] .ico{background:linear-gradient(135deg,hsl(var(--h,228) 42% 24%),hsl(var(--h,228) 38% 18%));color:hsl(var(--h,228) 92% 78%)}
:root[data-theme="dark"] .card .cat{background:hsl(var(--h,228) 42% 22%);color:hsl(var(--h,228) 90% 78%)}
nav a{justify-content:flex-start;align-items:center;gap:10px}
nav a small{margin-left:auto}
nav .ico{width:26px;height:26px;border-radius:8px}
nav .ico svg{width:15px;height:15px}
.row h1,.row h2,main>h1.has-ico,.cat-banner h1{display:flex;align-items:center;gap:12px}
.row h2 .ico{width:30px;height:30px;border-radius:9px}
.row h2 .ico svg{width:17px;height:17px}
main>h1.has-ico .ico,.row h1 .ico,.cat-banner h1 .ico{width:46px;height:46px;border-radius:14px}
main>h1.has-ico .ico svg,.row h1 .ico svg,.cat-banner h1 .ico svg{width:24px;height:24px}
.mark{transition:transform .55s cubic-bezier(.2,.7,.2,1),border-radius .5s}
.brand:hover .mark{transform:rotate(90deg) scale(1.06);border-radius:50%}
.brand:hover .mark::after{transform:rotate(-45deg) scale(.85)}

/* cards: tilt, spotlight, colourful hover */
.card{padding-left:66px;min-height:84px;
  transform:perspective(700px) rotateX(var(--rx,0deg)) rotateY(var(--ry,0deg));
  transition:transform .16s ease,border-color .22s,box-shadow .25s}
.card:hover{box-shadow:0 14px 32px -14px hsl(var(--h,228) 85% 42% / .52)}
.card:hover .ico{transform:scale(1.1) rotate(-5deg);box-shadow:0 6px 14px -6px hsl(var(--h,228) 80% 45% / .5)}
.card .ico{position:absolute;left:14px;top:16px}
.card::before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;opacity:0;transition:opacity .22s;
  background:radial-gradient(240px circle at var(--mx,50%) var(--my,50%),hsl(var(--h,228) 92% 60% / .2),transparent 70%)}
.card::after{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:hsl(var(--h,228) 85% 56%);opacity:0;transition:opacity .22s}
.card:hover::before,.card:hover::after{opacity:1}
.card.rv:not(.in){opacity:0;transform:translateY(18px)}
.card.rv{transition:opacity .55s ease var(--d,0ms),transform .55s cubic-bezier(.2,.7,.2,1) var(--d,0ms)}
@keyframes pop{0%{transform:scale(1)}40%{transform:scale(1.55) rotate(14deg)}100%{transform:scale(1)}}
.star.pop{animation:pop .42s ease}

/* chips, buttons & ripples */
.chip{transition:transform .16s,border-color .16s,background .16s,box-shadow .16s}
.chip:hover{transform:translateY(-2px);box-shadow:0 6px 16px -10px var(--accent)}
.btn{transition:transform .14s,box-shadow .2s,opacity .2s,border-color .2s}
.btn:hover:not(:disabled){border-color:var(--accent)}
.btn.primary:hover:not(:disabled){transform:translateY(-1.5px);box-shadow:0 10px 24px -10px var(--accent)}
.btn:active:not(:disabled),.chip:active{transform:scale(.97)}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes shimmer{from{background-position:200% 0}to{background-position:-200% 0}}
.btn.busy::before{content:"";display:inline-block;width:13px;height:13px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .65s linear infinite}
.btn.primary.busy{background-image:linear-gradient(110deg,var(--accent) 25%,rgba(255,255,255,.32) 50%,var(--accent2) 75%);background-size:200% 100%;animation:shimmer 1.1s linear infinite}
.ripple{position:absolute;border-radius:50%;transform:scale(0);background:color-mix(in srgb,currentColor 24%,transparent);pointer-events:none;animation:rip .55s ease-out forwards}
@keyframes rip{to{transform:scale(3.4);opacity:0}}

/* drop zones & floating file-type badges */
.dz-ico{position:relative;display:grid;place-items:center;width:60px;height:60px;border-radius:50%;margin-bottom:6px;background:linear-gradient(135deg,var(--soft),color-mix(in srgb,var(--accent2) 20%,var(--panel)));color:var(--accent)}
.dz-ico svg{width:28px;height:28px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;animation:float 2.4s ease-in-out infinite}
.dz-ico::after{content:"";position:absolute;inset:0;border-radius:50%;border:2px solid var(--accent);opacity:0;animation:ring 2.4s ease-out infinite}
.dz-badges{display:flex;flex-wrap:wrap;justify-content:center;gap:6px;margin-top:6px;pointer-events:none}
.dz-tag{font:700 11px ui-monospace,monospace;padding:3px 8px;border-radius:999px;background:hsl(var(--h,228) 90% 94%);color:hsl(var(--h,228) 72% 38%);transition:transform .25s ease}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]) .dz-tag{background:hsl(var(--h,228) 42% 22%);color:hsl(var(--h,228) 90% 78%)}}
:root[data-theme="dark"] .dz-tag{background:hsl(var(--h,228) 42% 22%);color:hsl(var(--h,228) 90% 78%)}
.drop:hover .dz-tag:nth-child(odd){transform:translateY(-3px) rotate(-3deg)}
.drop:hover .dz-tag:nth-child(even){transform:translateY(-3px) rotate(3deg)}
.drop{transition:background .18s,transform .2s,box-shadow .22s,border-color .2s}
.drop:hover{box-shadow:0 16px 38px -18px var(--accent)}
.drop.over{transform:scale(1.015);box-shadow:0 0 0 4px color-mix(in srgb,var(--accent) 20%,transparent),0 20px 44px -18px var(--accent)}
.drop.over .dz-ico svg{animation:float .45s ease-in-out infinite}
@keyframes float{0%,100%{transform:translateY(2px)}50%{transform:translateY(-6px)}}
@keyframes ring{0%{transform:scale(1);opacity:.55}100%{transform:scale(1.95);opacity:0}}
.files li{animation:slidein .22s ease}
@keyframes slidein{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}

/* interactive color studio for color-tools */
.col-studio{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:14px 16px;margin-bottom:14px;background:var(--panel);border:1px solid var(--line);border-radius:14px}
.col-preview{width:64px;height:64px;border-radius:14px;border:2px solid var(--line);display:grid;place-items:center;font:700 12px ui-monospace,monospace;flex:none;transition:background .2s,transform .2s;box-shadow:0 10px 24px -12px rgba(0,0,0,.35)}
.col-preview:hover{transform:scale(1.06)}
.col-pick-input{width:44px;height:38px;padding:2px;border-radius:9px;border:1px solid var(--line);background:var(--panel);cursor:pointer}
.col-presets{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.col-presets button{width:24px;height:24px;border-radius:7px;border:2px solid var(--panel);box-shadow:0 0 0 1px var(--line);cursor:pointer;transition:transform .16s}
.col-presets button:hover{transform:scale(1.18)}

/* live stat badges */
.stat-pill{font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px;background:var(--soft);color:var(--accent);font-variant-numeric:tabular-nums}

/* results & animations */
.result{position:relative;padding-right:76px;animation:slidein .25s ease}
.okmark{position:absolute;right:18px;top:14px;width:44px;height:44px;color:var(--ok)}
.okmark .c{stroke-dasharray:145;stroke-dashoffset:145;animation:draw .6s ease forwards}
.okmark .t{stroke-dasharray:40;stroke-dashoffset:40;animation:draw .4s .45s ease forwards}
@keyframes draw{to{stroke-dashoffset:0}}
.result.err{animation:shake .4s}
@keyframes shake{20%{transform:translateX(-7px)}40%{transform:translateX(6px)}60%{transform:translateX(-4px)}80%{transform:translateX(3px)}}
.out.flash{animation:flash .6s ease}
@keyframes flash{from{background:var(--soft)}to{background:var(--panel)}}
.confetti{position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:80}

/* empty states */
.empty-art{display:flex;align-items:center;gap:16px}
.empty-art svg{width:54px;height:54px;flex:none;color:var(--accent);animation:float 3s ease-in-out infinite}

/* toast */
#toast{position:fixed;left:50%;bottom:28px;transform:translate(-50%,16px);opacity:0;pointer-events:none;z-index:70;
  background:var(--ink);color:var(--bg);padding:10px 18px;border-radius:999px;font-weight:600;font-size:14px;box-shadow:0 12px 30px -10px rgba(0,0,0,.45);transition:opacity .2s,transform .25s}
#toast.show{opacity:1;transform:translate(-50%,0)}

/* search palette */
#pal{backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px)}
@keyframes popin{from{opacity:0;transform:translateY(-10px) scale(.97)}to{opacity:1;transform:none}}
.pbox{animation:popin .18s ease;box-shadow:0 30px 80px -20px rgba(0,0,0,.5)}

/* page load */
@keyframes pagein{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
#app{animation:pagein .32s ease}

/* reduced motion */
@media(prefers-reduced-motion:no-preference){
  h1 .w{animation:rise .85s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i) * 85ms)}
  .hero-bg::before{animation:drift 16s ease-in-out infinite alternate}
  .hero-bg::after{animation:drift 20s ease-in-out infinite alternate-reverse}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}
  .card.rv:not(.in){opacity:1!important;transform:none!important}
  .okmark .c,.okmark .t{stroke-dashoffset:0!important}
}
@media(max-width:820px){.hero-bg{height:440px}.card{padding-left:62px}}

/* PocketKit visual refresh: calmer surfaces, clearer hierarchy, stronger touch targets */
:root{--bg:#f5f7fb;--panel:#fff;--panel2:#f8faff;--ink:#17233c;--muted:#53627a;--line:#e0e6f0;--accent:#315efb;--accent2:#7546e8;--soft:#eaf0ff;--on:#fff}
:root[data-theme="dark"]{--bg:#0d1423;--panel:#131d30;--panel2:#18243a;--ink:#eef3ff;--muted:#a3b0c7;--line:#273650;--soft:#202f55;--on:#10182a}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d1423;--panel:#131d30;--panel2:#18243a;--ink:#eef3ff;--muted:#a3b0c7;--line:#273650;--soft:#202f55;--on:#10182a}}
body{grid-template-columns:260px minmax(0,1fr);font-family:Inter,"Segoe UI",system-ui,sans-serif;letter-spacing:-.008em}
.side{padding:24px 16px 18px;background:color-mix(in srgb,var(--panel) 94%,var(--accent) 6%);box-shadow:8px 0 32px -30px rgba(23,35,60,.3)}
.brand{font-size:21px;margin:0 8px 22px}.mark{width:30px;height:30px;border-radius:10px}
.sbtn{padding:10px 12px;border-radius:12px;background:var(--panel);font-size:14px}
nav{gap:4px}nav a{padding:9px 11px;border-radius:11px;font-size:14px}nav a.on{background:var(--soft);color:var(--accent)}
main{max-width:1240px;padding:clamp(30px,5vw,64px) clamp(20px,5vw,72px) 96px}
main>h1{max-width:780px;font-size:clamp(38px,6vw,66px);line-height:1.02;letter-spacing:-.055em}
main>.lede{max-width:58ch;font-size:17px;line-height:1.65;margin-bottom:28px}
.hero-hint{background:color-mix(in srgb,var(--panel) 72%,var(--soft));font-size:11px;letter-spacing:.08em;text-transform:uppercase}
.hero-bg{height:660px;opacity:.62;-webkit-mask-image:linear-gradient(#000 38%,transparent 82%);mask-image:linear-gradient(#000 38%,transparent 82%)}
.drop{min-height:244px;border:1.5px dashed color-mix(in srgb,var(--accent) 45%,var(--line));border-radius:22px;background:color-mix(in srgb,var(--panel) 88%,var(--soft));box-shadow:0 22px 65px -42px color-mix(in srgb,var(--accent) 50%,transparent);gap:9px}
.drop:hover{border-color:var(--accent);background:color-mix(in srgb,var(--panel) 76%,var(--soft));transform:translateY(-2px)}
.drop b{font-size:24px;letter-spacing:-.035em}.drop span{font-size:14px}
.trust-row{display:flex;flex-wrap:wrap;gap:10px 24px;margin:15px 4px 28px;color:var(--muted);font-size:13px}
.trust-row span{display:flex;align-items:center;gap:8px}.trust-row i{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 3px color-mix(in srgb,var(--ok) 16%,transparent)}
#matches{margin-top:22px}.chips{gap:9px}.chip{padding:9px 15px;border-radius:12px}
h2{margin-top:46px;font-size:22px;letter-spacing:-.035em}.sub{font-size:14px}
.grid{grid-template-columns:repeat(auto-fill,minmax(min(100%,270px),1fr));gap:14px}
.card{min-height:102px;padding:18px 16px 17px 70px;border-radius:17px;background:var(--panel);box-shadow:0 7px 22px -20px rgba(23,35,60,.4)}
.card .ico{left:16px;top:19px}.card .cat{font-size:10px;letter-spacing:.07em}.card a{font-size:15px}.card p{margin-top:5px;line-height:1.45}
.cat-banner{padding:30px 32px;border-radius:22px}.cat-banner h1{font-size:clamp(34px,5vw,54px)}
.btn{min-height:42px;padding:10px 17px;border-radius:12px}.btn.primary{box-shadow:0 9px 24px -16px var(--accent)}
.privacy-note{align-self:center;color:var(--muted);font-size:13px}.files li{padding:11px 13px;border-radius:12px}.result{border-radius:16px;box-shadow:0 10px 30px -24px rgba(23,35,60,.35)}
input[type=text],input[type=number],input[type=password],input[type=search],select,textarea{border-radius:12px;padding:11px 12px}
.f{gap:6px}.opts{gap:14px 18px}
#pal .pbox{border-radius:18px}.pbox input{padding:17px 18px}
@media(max-width:820px){body{grid-template-columns:minmax(0,1fr)}.side{position:sticky;top:0;z-index:30;height:auto;padding:10px 14px 8px;border-bottom:1px solid var(--line);box-shadow:0 8px 22px -24px rgba(23,35,60,.4)}.brand{font-size:19px;margin:0 5px 9px}.mark{width:26px;height:26px}.sbtn{max-width:420px;margin:0 0 8px}nav{padding-bottom:3px}nav a{padding:7px 10px}.theme-box{margin-top:8px;padding-top:8px;gap:8px}.theme-row{gap:10px}.side .swatches{gap:5px}.swatch{width:19px;height:19px}main{padding:32px 18px 64px}main>h1{font-size:clamp(36px,10vw,54px)}main>.lede{font-size:16px}.drop{min-height:205px}.trust-row{gap:10px 16px}.card{padding-left:66px}.privacy-note{width:100%;font-size:12px}}
@media(max-width:520px){.theme-box{justify-content:flex-start}.theme-row{width:100%;justify-content:space-between}.theme-label{font-size:11px}.cpill{font-size:12px;padding:6px 9px}.filter-wrap{min-width:100%;max-width:none}.toolbar>.btn{width:100%}.drop b{font-size:21px}.trust-row{font-size:12px}.cat-banner{padding:22px 18px}.cat-banner h1{font-size:34px}}
@media(hover:none){.card:hover{transform:none;box-shadow:none}.drop:hover{transform:none}}


/* Refined interface: compact mobile header, clearer surfaces, and restrained motion */
.site-footer{grid-column:2;justify-self:center;width:100%;max-width:1240px;display:flex;justify-content:center;padding:18px clamp(20px,5vw,72px) 30px;border-top:1px solid var(--line);color:var(--muted);font-size:13px;letter-spacing:.01em}
.site-footer strong{color:var(--ink);font-weight:700}
.menu-toggle{display:none;align-items:center;justify-content:center;gap:8px;border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--ink);font:inherit;font-size:13px;font-weight:600;line-height:1;cursor:pointer;min-height:42px;padding:8px 11px;transition:background .18s,border-color .18s,transform .18s}
.menu-toggle:hover{border-color:var(--accent);background:var(--panel2)}
.menu-bars{display:flex;flex-direction:column;gap:4px;width:17px}
.menu-bars i{display:block;height:2px;border-radius:2px;background:currentColor;transition:transform .2s,opacity .2s}
.menu-toggle[aria-expanded="true"] .menu-bars i:first-child{transform:translateY(6px) rotate(45deg)}
.menu-toggle[aria-expanded="true"] .menu-bars i:nth-child(2){opacity:0}
.menu-toggle[aria-expanded="true"] .menu-bars i:last-child{transform:translateY(-6px) rotate(-45deg)}
.card{transform:none;transition:transform .2s ease,border-color .2s,box-shadow .22s}
.card:hover{transform:translateY(-3px);box-shadow:0 14px 30px -22px rgba(30,54,100,.45)}
.card:hover .ico{transform:translateY(-1px) scale(1.04);box-shadow:0 6px 14px -9px var(--accent)}
.drop{border-width:1px;background:color-mix(in srgb,var(--panel) 92%,var(--soft));box-shadow:0 18px 48px -38px color-mix(in srgb,var(--accent) 45%,transparent)}
.drop:hover{transform:translateY(-2px);box-shadow:0 20px 50px -36px color-mix(in srgb,var(--accent) 52%,transparent)}
.drop .dz-ico{animation:soft-float 3.4s ease-in-out infinite}
@keyframes soft-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
.btn.primary{box-shadow:0 8px 20px -14px var(--accent)}
.btn.primary:hover:not(:disabled){box-shadow:0 12px 26px -14px var(--accent)}
.result{border-color:color-mix(in srgb,var(--line) 70%,var(--accent) 30%)}
.result .bar .btn.primary{min-width:140px}
@keyframes menu-in{from{opacity:0;transform:translateY(-5px)}to{opacity:1;transform:none}}
@media(max-width:820px){
  .side{display:grid;grid-template-columns:minmax(0,auto) minmax(0,1fr) auto;grid-template-areas:"brand search menu" "nav nav nav" "theme theme theme";align-content:start;align-items:center;gap:0 9px;position:sticky;top:0;z-index:70;height:auto;min-height:58px;overflow:visible;padding:9px 12px;background:color-mix(in srgb,var(--panel) 92%,transparent);border-right:0;border-bottom:1px solid color-mix(in srgb,var(--line) 85%,transparent);box-shadow:0 8px 26px -22px rgba(23,35,60,.48);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px)}
  .brand{grid-area:brand;font-size:17px;gap:8px;white-space:nowrap;margin:0 2px}.mark{width:25px;height:25px}
  .sbtn{grid-area:search;min-width:0;max-width:none;width:100%;height:40px;margin:0;padding:7px 11px;border-radius:11px;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .sbtn kbd{display:none}
  .menu-toggle{display:inline-flex;grid-area:menu;width:42px;height:40px;padding:7px;border-radius:11px}
  .menu-toggle>span:last-child{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
  #nav{grid-area:nav;display:none;flex-direction:column;gap:3px;width:100%;max-height:min(54vh,420px);overflow:auto;padding:10px 0 4px;margin:9px 0 0;border-top:1px solid var(--line)}
  .side.nav-open #nav{display:flex;animation:menu-in .18s ease both}
  nav a{justify-content:flex-start;padding:8px 10px;border-radius:10px;white-space:normal}
  nav a small{display:block;margin-left:auto}
  nav hr{display:block;width:100%;margin:6px 0}
  .theme-box{display:none;grid-area:theme;position:static;width:100%;margin:8px 0 0;padding:10px 0 2px;border-top:1px solid var(--line);border-bottom:0}
  .side.nav-open .theme-box{display:flex;animation:menu-in .2s ease both}
  .theme-row{width:100%;gap:10px}.theme-label{font-size:11px}.swatch{width:20px;height:20px}
  main{padding:30px 18px 64px}
  .site-footer{grid-column:1;padding:17px 18px calc(22px + env(safe-area-inset-bottom));font-size:12px}
  main>h1{font-size:clamp(34px,8vw,52px);line-height:1.04}
  main>.lede{font-size:16px;line-height:1.6}
  .hero-bg{height:420px;opacity:.45}
  .drop{min-height:198px;padding:22px 16px;border-radius:19px}
  .trust-row{margin:12px 3px 22px;font-size:12px;gap:9px 15px}
  .toolbar{gap:8px}.grid{grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr))}
  .card{padding-left:66px}.privacy-note{width:100%;font-size:12px}
}
@media(max-width:480px){
  .side{grid-template-columns:minmax(0,auto) minmax(0,1fr) 40px;gap:0 7px;padding:8px 10px;min-height:54px}
  .brand{font-size:15px;gap:6px}.mark{width:23px;height:23px}.sbtn{height:38px;padding:6px 9px;font-size:12px}.menu-toggle{width:38px;height:38px}
  main{padding:25px 15px 52px}main>h1{font-size:clamp(32px,9vw,42px)}main>.lede{font-size:15px}
  .drop{min-height:180px}.drop b{font-size:20px}.dz-ico{width:52px;height:52px}
  .trust-row{gap:8px 12px}.trust-row span{font-size:11px}
  .toolbar>.btn{width:100%}.filter-wrap{min-width:100%;max-width:none}
  .opts{gap:10px 12px}.f{min-width:calc(50% - 8px)}.f.chk{min-width:auto}
  .result{padding:16px}.result .okmark{width:34px;height:34px;right:12px;top:12px}.result .bar .btn.primary{width:100%}
}
@media(hover:none){.card:hover{transform:none;box-shadow:0 7px 22px -20px rgba(23,35,60,.4)}.drop:hover{transform:none}}
@media(prefers-reduced-motion:reduce){.drop .dz-ico{animation:none}.menu-toggle,.menu-bars i{transition:none}}

"""

EXTRA_JS = r"""
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const finePointer = matchMedia('(hover: hover) and (pointer: fine)').matches;

  /* ---------- icons and colours ---------- */
  const ICONS = {
    images: '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/><path d="M4 18l5-5 4 4 3-3 4 4"/>',
    pdf: '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5"/><path d="M10 14h6M10 17h4"/>',
    data: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16M15 4v16"/>',
    developer: '<path d="M8 8l-4 4 4 4M16 8l4 4-4 4M13.5 5l-3 14"/>',
    text: '<path d="M5 6h14M12 6v13M9 19h6"/>',
    utilities: '<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
    files: '<path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z"/>',
    security: '<path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.8-1.2-8-4.5-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
    home: '<path d="M4 11l8-7 8 7v9H4z"/><path d="M10 20v-6h4v6"/>',
    saved: '<path d="M12 4l2.5 5.2 5.7.8-4.1 4 1 5.7-5.1-2.7-5.1 2.7 1-5.7-4.1-4 5.7-.8z"/>',
  };
  const HUES = {images: 335, pdf: 6, data: 158, developer: 232, text: 32, utilities: 190, files: 88, security: 276, home: 228, saved: 45};
  const ico = key => `<span class="ico" style="--h:${HUES[key] ?? 228}" aria-hidden="true"><svg viewBox="0 0 24 24">${ICONS[key] || ICONS.files}</svg></span>`;
  const keyByName = Object.fromEntries(CATS.map(c => [c[1], c[0]]));

  /* ---------- interactive theme & colour palette ---------- */
  const PALETTES = [
    {id: 'cobalt', name: 'Cobalt', l: '#2457ff', l2: '#7c3aed', ls: '#e4ebff', d: '#7b97ff', d2: '#a78bfa', ds: '#1b2a55'},
    {id: 'violet', name: 'Electric Violet', l: '#7c3aed', l2: '#ec4899', ls: '#efe7ff', d: '#a78bfa', d2: '#f472b6', ds: '#2a1d4d'},
    {id: 'rose', name: 'Coral Rose', l: '#e11d48', l2: '#f97316', ls: '#ffe4ea', d: '#fb7185', d2: '#fb923c', ds: '#441926'},
    {id: 'emerald', name: 'Emerald', l: '#059669', l2: '#06b6d4', ls: '#dcfce7', d: '#34d399', d2: '#22d3ee', ds: '#12382c'},
    {id: 'amber', name: 'Solar Amber', l: '#d97706', l2: '#e11d48', ls: '#fef3c7', d: '#fbbf24', d2: '#fb7185', ds: '#3f2b12'},
    {id: 'cyan', name: 'Ocean Cyan', l: '#0284c7', l2: '#10b981', ls: '#e0f2fe', d: '#38bdf8', d2: '#34d399', ds: '#133146'},
  ];

  function isDarkNow() {
    const t = store.get('pk.theme', 'auto');
    if (t === 'dark') return true;
    if (t === 'light') return false;
    return matchMedia('(prefers-color-scheme: dark)').matches;
  }

  function applyTheme(announce) {
    const mode = store.get('pk.theme', 'auto');
    const palId = store.get('pk.accent', 'cobalt');
    const pal = PALETTES.find(p => p.id === palId) || PALETTES[0];
    const root = document.documentElement;
    if (mode === 'auto') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', mode);
    const dk = isDarkNow();
    root.style.setProperty('--accent', dk ? pal.d : pal.l);
    root.style.setProperty('--accent2', dk ? pal.d2 : pal.l2);
    root.style.setProperty('--soft', dk ? pal.ds : pal.ls);
    $$('.mode-pills button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
    $$('.swatch').forEach(b => b.classList.toggle('on', b.dataset.pal === pal.id));
    window.dispatchEvent(new Event('pk-theme'));
    if (announce) toast(announce);
  }

  function mountThemeBox() {
    const side = $('.side');
    if (!side || $('.theme-box')) return;
    const box = document.createElement('div');
    box.className = 'theme-box';
    box.innerHTML = `
      <div class="theme-row">
        <span class="theme-label">Theme</span>
        <div class="mode-pills" role="group" aria-label="Color mode">
          <button type="button" data-mode="auto">Auto</button>
          <button type="button" data-mode="light">Light</button>
          <button type="button" data-mode="dark">Dark</button>
        </div>
      </div>
      <div class="theme-row">
        <span class="theme-label">Color</span>
        <div class="swatches" role="group" aria-label="Accent color">
          ${PALETTES.map(p => `<button type="button" class="swatch" data-pal="${p.id}" title="${p.name}" aria-label="${p.name}" style="background:linear-gradient(135deg,${p.l},${p.l2})"></button>`).join('')}
        </div>
      </div>`;
    side.appendChild(box);
    box.addEventListener('click', e => {
      const mb = e.target.closest('.mode-pills button');
      if (mb) { store.set('pk.theme', mb.dataset.mode); applyTheme('Theme: ' + mb.textContent); return; }
      const sb = e.target.closest('.swatch');
      if (sb) {
        const pal = PALETTES.find(p => p.id === sb.dataset.pal);
        store.set('pk.accent', sb.dataset.pal);
        applyTheme('Color: ' + pal.name);
        const r = sb.getBoundingClientRect();
        burst(r.left + r.width / 2, r.top + r.height / 2, 16);
      }
    });
    applyTheme();
  }
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme());

  function mountMobileNavigation() {
    const side = $('.side'), button = $('#menuToggle'), nav = $('#nav');
    if (!side || !button || !nav || button.dataset.bound) return;
    button.dataset.bound = '1';
    const setOpen = open => {
      side.classList.toggle('nav-open', open);
      button.setAttribute('aria-expanded', String(open));
      button.setAttribute('aria-label', open ? 'Close navigation menu' : 'Open navigation menu');
    };
    button.addEventListener('click', () => setOpen(!side.classList.contains('nav-open')));
    nav.addEventListener('click', e => { if (e.target.closest('a')) setOpen(false); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') setOpen(false); });
    document.addEventListener('pointerdown', e => {
      if (side.classList.contains('nav-open') && !side.contains(e.target)) setOpen(false);
    });
    matchMedia('(min-width: 821px)').addEventListener('change', e => { if (e.matches) setOpen(false); });
  }

  /* ---------- hero: colourful interactive constellation + click ripples ---------- */
  function startHero(wrap) {
    const cv = $('canvas', wrap), ctx = cv.getContext('2d');
    let w = 0, h = 0, pts = [], ripples = [], mx = -1e3, my = -1e3, vis = true;
    const hueList = Object.values(HUES);
    let accent = '#2457ff';
    const readCol = () => { accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || accent; };

    function size() {
      const r = wrap.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
      w = r.width; h = r.height; cv.width = w * d; cv.height = h * d; ctx.setTransform(d, 0, 0, d, 0, 0);
      const n = Math.min(85, Math.max(18, Math.round(w * h / 10500)));
      pts = Array.from({length: n}, (_, idx) => ({
        x: Math.random() * w, y: Math.random() * h,
        vx: (Math.random() - .5) * .65, vy: (Math.random() - .5) * .65,
        r: Math.random() * 2 + 1.1,
        c: idx % 3 === 0 ? null : `hsl(${hueList[idx % hueList.length]} 86% 62%)`
      }));
      readCol(); frame();
    }

    function frame() {
      ctx.clearRect(0, 0, w, h);
      if (mx > 0 && my > 0) {
        const g = ctx.createRadialGradient(mx, my, 0, mx, my, 170);
        g.addColorStop(0, 'rgba(125, 145, 255, 0.16)');
        g.addColorStop(1, 'transparent');
        ctx.fillStyle = g;
        ctx.beginPath(); ctx.arc(mx, my, 170, 0, 6.2832); ctx.fill();
      }
      for (const p of pts) {
        if (!reduce) {
          const dx = mx - p.x, dy = my - p.y, dm = Math.hypot(dx, dy);
          if (dm > 12 && dm < 150) { p.x += (dx / dm) * .28; p.y += (dy / dm) * .28; }
          p.x += p.vx; p.y += p.vy;
          if (p.x < 0 || p.x > w) p.vx *= -1;
          if (p.y < 0 || p.y > h) p.vy *= -1;
        }
        ctx.fillStyle = p.c || accent;
        ctx.globalAlpha = .72;
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, 6.2832); ctx.fill();
      }
      ctx.lineWidth = 1;
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i];
        for (let j = i + 1; j < pts.length; j++) {
          const b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d < 125) {
            ctx.strokeStyle = a.c || accent;
            ctx.globalAlpha = (1 - d / 125) * .32;
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
          }
        }
        const dm = Math.hypot(a.x - mx, a.y - my);
        if (dm < 175) {
          ctx.strokeStyle = a.c || accent;
          ctx.globalAlpha = (1 - dm / 175) * .72;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(mx, my); ctx.stroke();
        }
      }
      for (let i = ripples.length - 1; i >= 0; i--) {
        const rp = ripples[i];
        rp.r += 4.5; rp.a -= .022;
        if (rp.a <= 0) { ripples.splice(i, 1); continue; }
        ctx.strokeStyle = rp.c; ctx.lineWidth = 2; ctx.globalAlpha = rp.a;
        ctx.beginPath(); ctx.arc(rp.x, rp.y, rp.r, 0, 6.2832); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    addEventListener('pointermove', e => { const r = wrap.getBoundingClientRect(); mx = e.clientX - r.left; my = e.clientY - r.top; }, {passive: true});
    document.addEventListener('pointerdown', e => {
      if (PAGE.type !== 'home' || reduce) return;
      if (e.target.closest('a,button,input,label,.card')) return;
      const r = wrap.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      if (x >= 0 && x <= r.width && y >= 0 && y <= r.height) {
        ripples.push({x, y, r: 6, a: .75, c: accent});
        burst(e.clientX, e.clientY, 18);
      }
    });
    new ResizeObserver(size).observe(wrap);
    new IntersectionObserver(es => { vis = es[0].isIntersecting; }).observe(wrap);
    addEventListener('pk-theme', () => { readCol(); frame(); });
    if (!reduce) (function loop() { if (vis && !document.hidden) frame(); requestAnimationFrame(loop); })();
  }

  /* ---------- confetti ---------- */
  function burst(x, y, count = 44) {
    if (reduce) return;
    const cv = document.createElement('canvas'); cv.className = 'confetti'; cv.width = innerWidth; cv.height = innerHeight;
    document.body.appendChild(cv);
    const ctx = cv.getContext('2d'), cols = ['#2457ff', '#ff5c8a', '#ffb703', '#06d6a0', '#8e7dff', '#38bdf8'];
    const ps = Array.from({length: count}, () => {
      const a = Math.random() * 6.2832, s = 2.5 + Math.random() * 6;
      return {x, y, vx: Math.cos(a) * s, vy: Math.sin(a) * s - 3.8, r: 3 + Math.random() * 3.8, c: cols[Math.random() * cols.length | 0], rot: Math.random() * 6, vr: (Math.random() - .5) * .4, life: 1};
    });
    let last = performance.now();
    (function tick(now) {
      const dt = Math.min((now - last) / 16.7, 3); last = now; ctx.clearRect(0, 0, cv.width, cv.height); let alive = 0;
      for (const p of ps) {
        p.vy += .26 * dt; p.vx *= .985; p.x += p.vx * dt; p.y += p.vy * dt; p.rot += p.vr * dt; p.life -= .014 * dt;
        if (p.life > 0 && p.y < cv.height + 20) {
          alive++; ctx.save(); ctx.globalAlpha = Math.max(p.life, 0); ctx.translate(p.x, p.y); ctx.rotate(p.rot);
          ctx.fillStyle = p.c; ctx.fillRect(-p.r, -p.r / 2, p.r * 2, p.r); ctx.restore();
        }
      }
      alive ? requestAnimationFrame(tick) : cv.remove();
    })(last);
  }

  /* ---------- toast ---------- */
  function toast(msg) {
    let t = $('#toast');
    if (!t) { t = document.createElement('div'); t.id = 'toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
    t.textContent = msg; t.classList.remove('show'); void t.offsetWidth; t.classList.add('show');
    clearTimeout(t._t); t._t = setTimeout(() => t.classList.remove('show'), 1900);
  }

  /* ---------- button & chip click ripples ---------- */
  document.addEventListener('pointerdown', e => {
    if (reduce) return;
    const el = e.target.closest('.btn, .chip, nav a');
    if (!el || el.disabled) return;
    const r = el.getBoundingClientRect(), d = Math.max(r.width, r.height);
    const sp = document.createElement('span');
    sp.className = 'ripple';
    sp.style.width = sp.style.height = d + 'px';
    sp.style.left = (e.clientX - r.left - d / 2) + 'px';
    sp.style.top = (e.clientY - r.top - d / 2) + 'px';
    el.appendChild(sp);
    setTimeout(() => sp.remove(), 600);
  });

  /* ---------- card reveal ---------- */
  const revealIO = ('IntersectionObserver' in window && !reduce) ? new IntersectionObserver(es => {
    es.forEach(e => {
      if (!e.isIntersecting) return;
      const c = e.target; revealIO.unobserve(c); c.classList.add('in');
      setTimeout(() => c.classList.remove('rv', 'in'), 900);
    });
  }, {rootMargin: '0px 0px -6% 0px'}) : null;

  /* ---------- home interactive filter & randomizer ---------- */
  function mountHomeControls() {
    if (PAGE.type !== 'home' || $('.toolbar')) return;
    const chips = $('.chips');
    if (!chips) return;
    const bar = document.createElement('div');
    bar.innerHTML = `
      <div class="toolbar">
        <div class="filter-wrap">
          <svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
          <input type="search" id="homeFilter" placeholder="Filter all ${TOOLS.length} tools…" autocomplete="off" aria-label="Filter tools">
        </div>
        <button type="button" class="btn" id="randTool" title="Jump to a random tool">🎲 Surprise me</button>
      </div>
      <div class="cat-pills" role="group" aria-label="Filter by category">
        <button type="button" class="cpill on" data-cat="all" style="--h:228"><span class="cdot"></span>All (${TOOLS.length})</button>
        ${CATS.map(c => `<button type="button" class="cpill" data-cat="${c[0]}" style="--h:${HUES[c[0]] ?? 228}"><span class="cdot"></span>${esc(c[1])}</button>`).join('')}
      </div>
      <div id="homeFiltered"></div>`;
    chips.insertAdjacentElement('afterend', bar);

    let activeCat = 'all';
    const inp = $('#homeFilter'), out = $('#homeFiltered');
    const sections = [];
    let cur = bar.nextElementSibling;
    while (cur) { sections.push(cur); cur = cur.nextElementSibling; }

    function applyFilter() {
      const q = inp.value.trim().toLowerCase();
      const filtering = activeCat !== 'all' || q.length > 0;
      sections.forEach(el => { el.style.display = filtering ? 'none' : ''; });
      if (!filtering) { out.innerHTML = ''; return; }
      const list = TOOLS.filter(t => (activeCat === 'all' || t.cat === activeCat) && (!q || (t.name + ' ' + t.desc + ' ' + t.cat).toLowerCase().includes(q)));
      out.innerHTML = list.length
        ? `<div class="row"><h2>${activeCat === 'all' ? 'Matching tools' : esc(catName[activeCat])} (${list.length})</h2>${activeCat !== 'all' ? `<a href="/c/${activeCat}/">Open category →</a>` : ''}</div>${grid(list)}`
        : `<p class="empty">No tools match “${esc(q)}”. Try another keyword.</p>`;
    }

    inp.addEventListener('input', applyFilter);
    bar.addEventListener('click', e => {
      const cp = e.target.closest('.cpill');
      if (cp) {
        activeCat = cp.dataset.cat;
        $$('.cpill', bar).forEach(b => b.classList.toggle('on', b === cp));
        applyFilter();
        return;
      }
      if (e.target.closest('#randTool')) {
        const t = TOOLS[Math.random() * TOOLS.length | 0];
        const r = e.target.closest('#randTool').getBoundingClientRect();
        burst(r.left + r.width / 2, r.top + r.height / 2, 24);
        toast('Opening ' + t.name + '…');
        setTimeout(() => { location.href = '/tools/' + t.id + '/'; }, 260);
      }
    });
  }

  /* ---------- color-tools interactive studio ---------- */
  function mountColorStudio() {
    if (PAGE.type !== 'tool' || PAGE.id !== 'color-tools' || $('.col-studio')) return;
    const io = $('.io'), in1 = $('#in1');
    if (!io || !in1) return;
    const presets = ['#2457ff', '#7c3aed', '#f43f5e', '#f59e0b', '#10b981', '#06b6d4', '#0f172a', '#ec4899'];
    const studio = document.createElement('div');
    studio.className = 'col-studio';
    studio.innerHTML = `
      <div class="col-preview" id="colPrev" style="background:#2457ff;color:#fff">#2457ff</div>
      <div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:4px">Pick a colour visually</div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <input type="color" class="col-pick-input" id="colPick" value="#2457ff" aria-label="Color picker">
          <div class="col-presets">${presets.map(c => `<button type="button" data-c="${c}" style="background:${c}" title="${c}" aria-label="Use ${c}"></button>`).join('')}</div>
        </div>
      </div>`;
    io.parentElement.insertBefore(studio, io);
    const pick = $('#colPick'), prev = $('#colPrev');
    function syncPreview(val) {
      let r, g, b, hex;
      const hm = val.trim().match(/^#?([0-9a-f]{3}|[0-9a-f]{6})$/i);
      const rm = val.trim().match(/^rgb\(?\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)\s*\)?$/i);
      if (hm) {
        let h = hm[1];
        if (h.length === 3) h = [...h].map(c => c + c).join('');
        hex = '#' + h.toLowerCase();
        r = parseInt(h.slice(0, 2), 16); g = parseInt(h.slice(2, 4), 16); b = parseInt(h.slice(4, 6), 16);
      } else if (rm && [+rm[1], +rm[2], +rm[3]].every(x => x <= 255)) {
        r = +rm[1]; g = +rm[2]; b = +rm[3];
        hex = '#' + [r, g, b].map(x => x.toString(16).padStart(2, '0')).join('');
      } else return;
      const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      prev.style.background = hex;
      prev.style.color = lum > 0.58 ? '#0e1a2b' : '#ffffff';
      prev.textContent = hex;
      pick.value = hex;
    }
    if (!in1.value.trim()) {
      in1.value = '#2457ff';
      setTimeout(() => in1.dispatchEvent(new Event('input')), 0);
    }
    syncPreview(in1.value);
    pick.addEventListener('input', () => { in1.value = pick.value; syncPreview(pick.value); in1.dispatchEvent(new Event('input')); });
    in1.addEventListener('input', () => syncPreview(in1.value));
    studio.addEventListener('click', e => {
      const b = e.target.closest('.col-presets button');
      if (!b) return;
      in1.value = b.dataset.c; syncPreview(b.dataset.c); in1.dispatchEvent(new Event('input'));
    });
  }

  /* ---------- decorate whatever the app has rendered ---------- */
  function decorate() {
    mountThemeBox();
    mountMobileNavigation();

    // sidebar icons
    $$('#nav a:not([data-dec])').forEach(a => {
      a.dataset.dec = 1;
      const m = a.getAttribute('href').match(/^\/c\/([^/]+)\//);
      a.insertAdjacentHTML('afterbegin', ico(m ? m[1] : a.getAttribute('href') === '/saved/' ? 'saved' : 'home'));
    });

    // cards: icon, colour, reveal
    let n = 0;
    $$('.card:not([data-dec])').forEach(c => {
      c.dataset.dec = 1;
      const key = keyByName[($('.cat', c) || {}).textContent] || 'files';
      c.style.setProperty('--h', HUES[key]);
      c.insertAdjacentHTML('afterbegin', ico(key));
      if (revealIO) { c.classList.add('rv'); c.style.setProperty('--d', (n++ % 8) * 40 + 'ms'); revealIO.observe(c); }
    });

    // home page
    if (PAGE.type === 'home') {
      $$('.row h2:not([data-dec])').forEach(h => {
        h.dataset.dec = 1;
        const link = h.parentElement.querySelector('a[href^="/c/"]'), m = link && link.getAttribute('href').match(/\/c\/([^/]+)\//);
        if (m) h.insertAdjacentHTML('afterbegin', ico(m[1]));
      });
      const h1 = $('main > h1:not([data-dec])');
      if (h1) {
        h1.dataset.dec = 1; const text = h1.textContent; h1.setAttribute('aria-label', text);
        const words = text.split(' ');
        h1.innerHTML = words.map((w, i) => `<span class="w${i >= words.length - 2 ? ' hl' : ''}" aria-hidden="true" style="--i:${i}">${esc(w)}</span>`).join(' ');
        if (!$('.hero-hint')) {
          h1.insertAdjacentHTML('beforebegin', '<div class="hero-hint"><span class="dot"></span>Interactive Studio · Click background to ripple</div>');
        }
      }
      const lede = $('.lede:not([data-dec])');
      if (lede) {
        lede.dataset.dec = 1; const m = lede.textContent.match(/^(\d+)/);
        if (m) {
          const target = +m[1], rest = lede.textContent.slice(m[1].length);
          lede.innerHTML = `<span class="cnt">${target}</span>${esc(rest)}`;
          if (!reduce) {
            const el = $('.cnt', lede), t0 = performance.now();
            (function step(now) { const p = Math.min((now - t0) / 900, 1); el.textContent = Math.round(target * (1 - Math.pow(1 - p, 3))); if (p < 1) requestAnimationFrame(step); })(t0);
          }
        }
      }
      if (!$('.hero-bg') && $('#app')) {
        const wrap = document.createElement('div'); wrap.className = 'hero-bg'; wrap.setAttribute('aria-hidden', 'true');
        wrap.innerHTML = '<div class="hero-orb"></div><canvas></canvas>'; $('#app').prepend(wrap); startHero(wrap);
      }
      mountHomeControls();
    } else if (PAGE.type === 'category') {
      const h1 = $('main > h1:not([data-dec])');
      if (h1 && !$('.cat-banner')) {
        h1.dataset.dec = 1; h1.classList.add('has-ico'); h1.insertAdjacentHTML('afterbegin', ico(PAGE.cat));
        const lede = $('.lede');
        const banner = document.createElement('div');
        banner.className = 'cat-banner';
        banner.style.setProperty('--h', HUES[PAGE.cat] ?? 228);
        banner.style.setProperty('--h2', ((HUES[PAGE.cat] ?? 228) + 42) % 360);
        h1.parentElement.insertBefore(banner, h1);
        banner.appendChild(h1);
        if (lede) banner.appendChild(lede);
      }
    } else if (PAGE.type === 'tool') {
      const h1 = $('.row h1:not([data-dec])'), t = TOOLS.find(x => x.id === PAGE.id);
      if (h1 && t) { h1.dataset.dec = 1; h1.insertAdjacentHTML('afterbegin', ico(t.cat)); }
      mountColorStudio();
    } else if (PAGE.type === 'saved') {
      $$('.empty:not([data-dec])').forEach(el => {
        el.dataset.dec = 1;
        el.innerHTML = `<div class="empty-art"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l2.4 5 5.6.8-4 3.9.9 5.5L12 15.6 7.1 18.2l.9-5.5-4-3.9 5.6-.8z"/></svg><div>${el.innerHTML}</div></div>`;
      });
    }

    // drop zones
    $$('.drop:not([data-dec])').forEach(d => {
      d.dataset.dec = 1;
      d.insertAdjacentHTML('afterbegin', '<div class="dz-ico" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 16V5M7 10l5-5 5 5"/><path d="M5 19h14"/></svg></div>');
      if (!d.querySelector('.dz-badges') && PAGE.type === 'home') {
        d.insertAdjacentHTML('beforeend', '<div class="dz-badges" aria-hidden="true"><span class="dz-tag" style="--h:335">PNG / JPG</span><span class="dz-tag" style="--h:6">PDF</span><span class="dz-tag" style="--h:158">CSV / JSON</span><span class="dz-tag" style="--h:88">ZIP</span><span class="dz-tag" style="--h:32">TXT</span></div>');
      }
    });

    // busy buttons
    $$('.btn.primary[id="go"]').forEach(b => b.classList.toggle('busy', b.disabled && /…|\.\.\./.test(b.textContent)));

    // results: animated check + confetti
    $$('.result:not(.err):not([data-dec])').forEach(r => {
      r.dataset.dec = 1;
      r.insertAdjacentHTML('afterbegin', '<svg class="okmark" viewBox="0 0 52 52" aria-hidden="true"><circle class="c" cx="26" cy="26" r="23" fill="none" stroke="currentColor" stroke-width="3"/><path class="t" d="M15 27l8 8 15-17" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>');
      if ($('a.btn.primary', r)) { const b = $('.okmark', r).getBoundingClientRect(); burst(b.left + b.width / 2, b.top + b.height / 2); }
    });

    // live output flash & live size pill
    const out = $('#out');
    if (out) {
      const txt = out.textContent;
      if (out._last !== undefined && txt && txt !== out._last && !reduce) { out.classList.remove('flash'); void out.offsetWidth; out.classList.add('flash'); }
      out._last = txt;
      const lbl = out.parentElement && out.parentElement.querySelector('label');
      if (lbl) {
        let pill = $('.stat-pill', lbl);
        if (!pill) { pill = document.createElement('span'); pill.className = 'stat-pill'; lbl.appendChild(pill); }
        pill.textContent = txt ? txt.length.toLocaleString() + ' chars' : 'ready';
      }
    }
  }

  let queued = false;
  const obs = new MutationObserver(() => {
    if (queued) return; queued = true;
    requestAnimationFrame(() => { queued = false; obs.disconnect(); try { decorate(); } finally { obs.observe(document.body, {childList: true, subtree: true}); } });
  });

  /* ---------- pointer effects: tilt + spotlight ---------- */
  if (finePointer && !reduce) {
    document.addEventListener('pointermove', e => {
      const c = e.target.closest && e.target.closest('.card'); if (!c) return;
      const r = c.getBoundingClientRect(), px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height;
      c.style.setProperty('--mx', (px * 100) + '%'); c.style.setProperty('--my', (py * 100) + '%');
      if (!c.classList.contains('rv')) { c.style.setProperty('--rx', ((.5 - py) * 6).toFixed(2) + 'deg'); c.style.setProperty('--ry', ((px - .5) * 8).toFixed(2) + 'deg'); }
    }, {passive: true});
    document.addEventListener('pointerout', e => {
      const c = e.target.closest && e.target.closest('.card');
      if (c && !c.contains(e.relatedTarget)) { c.style.setProperty('--rx', '0deg'); c.style.setProperty('--ry', '0deg'); }
    });
  }

  /* ---------- favourites & copy feedback ---------- */
  document.addEventListener('click', e => {
    const b = e.target.closest && e.target.closest('.star');
    if (b) {
      setTimeout(() => {
        const on = b.getAttribute('aria-pressed') === 'true';
        b.classList.remove('pop'); void b.offsetWidth; b.classList.add('pop');
        if (on) { const r = b.getBoundingClientRect(); burst(r.left + r.width / 2, r.top + r.height / 2, 16); }
        toast(on ? '★ Added to favorites' : 'Removed from favorites');
      }, 0);
      return;
    }
    const cp = e.target.closest && e.target.closest('#copy');
    if (cp) {
      const r = cp.getBoundingClientRect();
      burst(r.left + r.width / 2, r.top + r.height / 2, 18);
      toast('Copied to clipboard!');
    }
  });

  /* ---------- scroll progress ---------- */
  const sp = document.createElement('div'); sp.id = 'sp'; sp.setAttribute('aria-hidden', 'true'); document.body.appendChild(sp);
  let ticking = false;
  const onScroll = () => {
    if (ticking) return; ticking = true;
    requestAnimationFrame(() => {
      const max = document.documentElement.scrollHeight - innerHeight;
      sp.style.setProperty('--p', max > 0 ? Math.min(scrollY / max, 1) : 0); ticking = false;
    });
  };
  addEventListener('scroll', onScroll, {passive: true}); onScroll();

  decorate();
  obs.observe(document.body, {childList: true, subtree: true});
})();
"""

JS = r"""
const MAX_UPLOAD_BYTES=__MAX_UPLOAD_BYTES__;
const UPLOAD_THRESHOLD_BYTES=512*1024;
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const store={get(k,d){try{const v=JSON.parse(localStorage.getItem(k));return v==null?d:v}catch{return d}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v))}catch{}}};
const byId=Object.fromEntries(TOOLS.map(t=>[t.id,t])), catName=Object.fromEntries(CATS.map(c=>[c[0],c[1]]));
const favs=()=>store.get('pk.fav',[]), recent=()=>store.get('pk.recent',[]);
const fmtSize=n=>n<1024?n+' B':n<1048576?(n/1024).toFixed(1)+' KB':(n/1048576).toFixed(2)+' MB';
const H={
  sortKeys(v){if(Array.isArray(v))return v.map(H.sortKeys);if(v&&typeof v==='object')return Object.fromEntries(Object.keys(v).sort().map(k=>[k,H.sortKeys(v[k])]));return v},
  b64enc(s){const b=new TextEncoder().encode(s);let x='';b.forEach(c=>x+=String.fromCharCode(c));return btoa(x)},
  b64dec(s){const x=atob(s);return new TextDecoder().decode(Uint8Array.from(x,c=>c.charCodeAt(0)))}
};

/* ---------- hand-off of dropped files between pages (IndexedDB) ---------- */
const idb=()=>new Promise((res,rej)=>{const r=indexedDB.open('pk',1);r.onupgradeneeded=()=>r.result.createObjectStore('h');r.onsuccess=()=>res(r.result);r.onerror=()=>rej(r.error)});
async function putFiles(f){try{const db=await idb();return await new Promise((res,rej)=>{const tx=db.transaction('h','readwrite');tx.objectStore('h').put(f,'files');tx.oncomplete=res;tx.onerror=()=>rej(tx.error)})}catch{}}
async function takeFiles(){try{const db=await idb();return await new Promise(res=>{const tx=db.transaction('h','readwrite'),s=tx.objectStore('h'),g=s.get('files');g.onsuccess=()=>{s.delete('files');res(g.result||[])};g.onerror=()=>res([])})}catch{return[]}}

/* ---------- shared UI ---------- */
function card(t){
  const on=favs().includes(t.id);
  return `<div class="card"><span class="cat">${esc(catName[t.cat])}</span><br><a href="/tools/${t.id}/">${esc(t.name)}</a><p>${esc(t.desc)}</p><button class="star" data-id="${t.id}" aria-pressed="${on}" aria-label="Favorite ${esc(t.name)}" title="Favorite">${on?'★':'☆'}</button></div>`;
}
const grid=ts=>`<div class="grid">${ts.map(card).join('')}</div>`;
document.addEventListener('click',e=>{
  const b=e.target.closest('.star'); if(!b)return;
  const id=b.dataset.id; let f=favs(); f=f.includes(id)?f.filter(x=>x!==id):[id,...f]; store.set('pk.fav',f);
  $$('.star[data-id="'+id+'"]').forEach(s=>{const on=f.includes(id);s.setAttribute('aria-pressed',on);s.textContent=on?'★':'☆'});
  if(PAGE.type==='saved')render();
});
function nav(){
  const here=PAGE.type==='category'?PAGE.cat:PAGE.type;
  $('#nav').innerHTML=`<a href="/" class="${here==='home'?'on':''}">Home</a><a href="/saved/" class="${here==='saved'?'on':''}">Saved</a><hr>`+
    CATS.map(c=>`<a href="/c/${c[0]}/" class="${here===c[0]?'on':''}">${esc(c[1])}<small>${TOOLS.filter(t=>t.cat===c[0]).length}</small></a>`).join('');
}

/* ---------- search palette ---------- */
const pal=$('#pal'), pin=$('#pin'), plist=$('#plist'); let hits=[], sel=0;
function score(t,q){const n=t.name.toLowerCase();if(n.startsWith(q))return 3;if(n.includes(q))return 2;if((t.desc+' '+t.cat+' '+t.id).toLowerCase().includes(q))return 1;return 0}
function paint(){
  const q=pin.value.trim().toLowerCase();
  hits=(q?TOOLS.map(t=>[score(t,q),t]).filter(x=>x[0]).sort((a,b)=>b[0]-a[0]).map(x=>x[1]):TOOLS).slice(0,30); sel=0;
  plist.innerHTML=hits.length?hits.map((t,i)=>`<li><a href="/tools/${t.id}/" class="${i?'':'on'}">${esc(t.name)}<small>${esc(catName[t.cat])}</small></a></li>`).join(''):'<li><a>No tool matches. Try a different word.</a></li>';
}
function openPal(){pal.hidden=false;pin.value='';paint();pin.focus()}
function closePal(){pal.hidden=true}
$('#openSearch').onclick=openPal; pin.oninput=paint; pal.onclick=e=>{if(e.target===pal)closePal()};
function mark(){$$('a',plist).forEach((a,i)=>a.classList.toggle('on',i===sel));const a=$$('a',plist)[sel];a&&a.scrollIntoView({block:'nearest'})}
document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();pal.hidden?openPal():closePal();return}
  if(e.key==='/'&&!/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)&&pal.hidden){e.preventDefault();openPal();return}
  if(pal.hidden)return;
  if(e.key==='Escape')closePal();
  else if(e.key==='ArrowDown'){e.preventDefault();sel=Math.min(sel+1,hits.length-1);mark()}
  else if(e.key==='ArrowUp'){e.preventDefault();sel=Math.max(sel-1,0);mark()}
  else if(e.key==='Enter'&&hits[sel])location.href='/tools/'+hits[sel].id+'/';
});
$('#kbd').textContent=/Mac|iP/.test(navigator.platform)?'⌘K':'Ctrl K';

/* ---------- pages ---------- */
function kindsOf(f){
  const ext=(f.name.split('.').pop()||'').toLowerCase(), k=new Set(['any']);
  if(f.type.startsWith('image/')||['png','jpg','jpeg','webp','gif','bmp','tif','tiff'].includes(ext))k.add('image');
  if(ext==='pdf')k.add('pdf'); if(['csv','tsv'].includes(ext))k.add('csv'); if(ext==='json'){k.add('json');}
  if(ext==='zip')k.add('zip'); if(['txt','md','json','csv','log'].includes(ext))k.add('text');
  return k;
}
function matchTools(files){
  const k=kindsOf(files[0]);
  return TOOLS.filter(t=>t.kind==='server'?(k.has(t.accept)&&(t.accept!=='any'||true)):t.drop.some(d=>k.has(d)))
    .sort((a,b)=>(a.accept==='any')-(b.accept==='any')).slice(0,14);
}
function home(){
  const quick=QUICK.map(id=>byId[id]).filter(Boolean), fv=favs().map(i=>byId[i]).filter(Boolean), rc=recent().map(i=>byId[i]).filter(Boolean).slice(0,6);
  $('#app').innerHTML=`<h1>Make file work feel effortless.</h1>
  <p class="lede">Convert, clean, and create with ${TOOLS.length} focused tools for images, PDFs, data, text, and everyday tasks.</p>
  <label class="drop" id="drop"><input type="file" id="hf" multiple hidden><b>Drop files to get started</b><span>or click to browse your device</span></label>
  <div class="trust-row" aria-label="How PocketKit handles your files"><span><i></i>Temporary processing</span><span><i></i>Uploads expire after 30 minutes</span><span><i></i>Free to use</span></div>
  <div id="matches"></div>
  <div class="chips">${quick.map(t=>`<a class="chip" href="/tools/${t.id}/">${esc(t.name)}</a>`).join('')}</div>
  ${fv.length?`<h2>Favorites</h2>${grid(fv)}`:''}
  ${rc.length?`<h2>Recent</h2>${grid(rc)}`:''}
  ${CATS.map(c=>{const ts=TOOLS.filter(t=>t.cat===c[0]);return `<div class="row"><h2>${esc(c[1])}</h2><a href="/c/${c[0]}/">All ${ts.length}</a></div><p class="sub">${esc(c[2])}</p>${grid(ts.slice(0,6))}`}).join('')}`;
  const drop=$('#drop'), hf=$('#hf');
  const handle=files=>{files=[...files];if(!files.length)return;const m=matchTools(files);
    $('#matches').innerHTML=`<h2>${files.length>1?files.length+' files':esc(files[0].name)}</h2><p class="sub">Choose what to do with ${files.length>1?'them':'it'}:</p><div class="chips">${m.map(t=>`<button class="chip primary" data-id="${t.id}">${esc(t.name)}</button>`).join('')}</div>`;
    $$('#matches .chip').forEach(b=>b.onclick=async()=>{await putFiles(files);location.href='/tools/'+b.dataset.id+'/'})};
  hf.onchange=()=>handle(hf.files);
  ['dragenter','dragover'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.add('over')}));
  ['dragleave','drop'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.remove('over')}));
  drop.addEventListener('drop',e=>handle(e.dataTransfer.files));
}
function category(){
  const c=CATS.find(x=>x[0]===PAGE.cat), ts=TOOLS.filter(t=>t.cat===c[0]);
  $('#app').innerHTML=`<h1>${esc(c[1])}</h1><p class="lede">${esc(c[2])}</p>${grid(ts)}`;
}
function saved(){
  const fv=favs().map(i=>byId[i]).filter(Boolean), rc=recent().map(i=>byId[i]).filter(Boolean);
  $('#app').innerHTML=`<h1>Saved</h1><p class="lede">Favorites and recent tools live in this browser only.</p>
  <h2>Favorites</h2>${fv.length?grid(fv):'<p class="empty">Tap the star on any tool to keep it here.</p>'}
  <h2>Recent</h2>${rc.length?grid(rc):'<p class="empty">Tools you open will show up here.</p>'}`;
}

/* ---------- tool pages ---------- */
function field(f){
  const id='o_'+f.key; let c;
  if(f.type==='select')c=`<select id="${id}">${f.choices.map(x=>{const [v,l]=Array.isArray(x)?x:[x,x];return `<option value="${esc(v)}"${String(v)===String(f.default)?' selected':''}>${esc(l)}</option>`}).join('')}</select>`;
  else if(f.type==='checkbox')c=`<input type="checkbox" id="${id}"${f.default?' checked':''}>`;
  else c=`<input type="${f.type==='number'?'number':'text'}" id="${id}" value="${esc(f.default)}" placeholder="${esc(f.placeholder)}" autocomplete="off"${f.type==='number'?' step="any"':''}>`;
  return `<label class="f${f.type==='checkbox'?' chk':''}" for="${id}">${f.type==='checkbox'?c+'<span>'+esc(f.label)+'</span>':'<span>'+esc(f.label)+'</span>'+c}</label>`;
}
function readOpts(fields){const o={};fields.forEach(f=>{const el=$('#o_'+f.key);o[f.key]=f.type==='checkbox'?el.checked:f.type==='number'?(el.value===''?'':Number(el.value)):el.value});return o}
function toolHead(t){
  const on=favs().includes(t.id);
  return `<a class="crumb" href="/c/${t.cat}/">← ${esc(catName[t.cat])}</a><div class="row"><h1 style="margin-top:8px">${esc(t.name)}</h1><button class="star" style="position:static;font-size:24px" data-id="${t.id}" aria-pressed="${on}" aria-label="Favorite" title="Favorite">${on?'★':'☆'}</button></div><p class="lede">${esc(t.desc)}</p>`;
}
async function clientTool(t){
  const n=t.inputs;
  $('#app').innerHTML=toolHead(t)+`<div class="opts">${t.fields.map(field).join('')}</div>
  <div class="io${n===0?' single':''}">
    ${n>=1?`<div class="pane"><label for="in1">${esc(t.labels[0])}</label><textarea id="in1" spellcheck="false"></textarea></div>`:''}
    ${n===2?`<div class="pane"><label for="in2">${esc(t.labels[1])}</label><textarea id="in2" spellcheck="false"></textarea></div>`:''}
    <div class="pane" ${n===2?'style="grid-column:1/-1"':''}><label>Result</label><div class="out" id="out" aria-live="polite"></div>
    <div class="bar"><button class="btn primary" id="copy">Copy</button><button class="btn" id="dl">Download</button>${n?'<button class="btn" id="clr">Clear</button>':'<button class="btn" id="again">Run again</button>'}</div></div>
  </div>`;
  const out=$('#out'), in1=$('#in1'), in2=$('#in2');
  let fn; try{fn=new Function('i','o','j','H','return (async()=>{'+t.fn+'})()')}catch(e){out.textContent='This tool has a script error: '+e.message;out.classList.add('err');return}
  let timer, seq=0, last='';
  async function run(){
    const my=++seq, i=in1?in1.value:'', j=in2?in2.value:'';
    if(n>=1&&!i.trim()&&!t.live_empty){out.textContent='';out.classList.remove('err');last='';return}
    try{const r=await fn(i,readOpts(t.fields),j,H); if(my!==seq)return; last=String(r);out.textContent=last;out.classList.remove('err')}
    catch(e){if(my!==seq)return;last='';out.textContent=e.message;out.classList.add('err')}
  }
  const later=()=>{clearTimeout(timer);timer=setTimeout(run,120)};
  [in1,in2].forEach(x=>x&&x.addEventListener('input',later));
  $$('.opts input,.opts select').forEach(x=>x.addEventListener('input',later));
  $('#copy').onclick=async e=>{try{await navigator.clipboard.writeText(last);e.target.textContent='Copied';setTimeout(()=>e.target.textContent='Copy',1200)}catch{e.target.textContent='Copy failed'}};
  $('#dl').onclick=()=>{if(!last)return;const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([last],{type:'text/plain'}));a.download=t.id+'.'+(t.ext||'txt');a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
  const c=$('#clr');if(c)c.onclick=()=>{in1.value='';if(in2)in2.value='';run();in1.focus()};
  const ag=$('#again');if(ag)ag.onclick=run;
  const handed=await takeFiles();
  if(handed.length&&in1){in1.value=await handed[0].text()}
  run();
}
async function serverTool(t){
  let files=[];
  $('#app').innerHTML=toolHead(t)+`<label class="drop" id="drop" style="min-height:130px"><input type="file" id="pick" ${t.multiple?'multiple':''} accept="${esc(t.accept_attr)}" hidden><b>${t.multiple?'Add files':'Add a file'}</b><span>Drop here or click to choose${t.accept_attr?'':'. Any type works.'}</span></label>
  <ul class="files" id="list"></ul><div class="opts">${t.fields.map(field).join('')}</div>
  <div class="bar"><button class="btn primary" id="go" disabled>${esc(t.cta)}</button><span class="privacy-note">Files are temporarily buffered during conversion and removed after download or expiration.</span></div><div id="res" aria-live="polite"></div>`;
  const list=$('#list'), go=$('#go'), res=$('#res'), drop=$('#drop'), pick=$('#pick');
  function paint(){
    list.innerHTML=files.map((f,i)=>`<li><span>${esc(f.name)}</span><small>${fmtSize(f.size)}</small>${t.multiple&&files.length>1?`<button data-m="${i},-1" aria-label="Move up">↑</button><button data-m="${i},1" aria-label="Move down">↓</button>`:''}<button data-r="${i}" aria-label="Remove">✕</button></li>`).join('');
    go.disabled=!files.length;
  }
  list.onclick=e=>{const b=e.target.closest('button');if(!b)return;
    if(b.dataset.r!=null)files.splice(+b.dataset.r,1);
    else if(b.dataset.m){const [i,d]=b.dataset.m.split(',').map(Number),k=i+d;if(k>=0&&k<files.length)[files[i],files[k]]=[files[k],files[i]]}
    paint()};
  const add=fl=>{fl=[...fl];files=t.multiple?files.concat(fl):fl.slice(0,1);paint();res.innerHTML=''};
  pick.onchange=()=>{add(pick.files);pick.value=''};
  ['dragenter','dragover'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.add('over')}));
  ['dragleave','drop'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.remove('over')}));
  drop.addEventListener('drop',e=>add(e.dataTransfer.files));
  const handed=await takeFiles(); if(handed.length)add(handed);
  go.onclick=async()=>{
    go.disabled=true;go.textContent='Working…';res.innerHTML='';
    const total=files.reduce((s,f)=>s+f.size,0);
    if(total>MAX_UPLOAD_BYTES){res.innerHTML=`<div class="result err">The selected files exceed PocketKit ${Math.floor(MAX_UPLOAD_BYTES/1048576)} MB total upload limit.</div>`;go.disabled=!files.length;go.textContent=t.cta;return;}
    const o=readOpts(t.fields);
    let r=null, uploadId=null, resultId=null;
    try{
      if(total<=UPLOAD_THRESHOLD_BYTES){
        const fd=new FormData(); files.forEach(f=>fd.append('files',f));
        Object.keys(o).forEach(k=>fd.append(k,o[k]));
        r=await fetch('/api/'+t.id,{method:'POST',body:fd});
      }else{
        const start=await fetch('/api/'+t.id+'/uploads',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({files:files.map(f=>({name:f.name,size:f.size}))})});
        const init=await start.json(); if(!start.ok)throw new Error(init.error||'Could not start this upload.');
        uploadId=init.upload_id;
        let sent=0;
        for(let i=0;i<files.length;i++){
          const f=files[i], count=Math.ceil(f.size/init.chunk_size);
          for(let k=0;k<count;k++){
            const chunk=f.slice(k*init.chunk_size,Math.min(f.size,(k+1)*init.chunk_size));
            const cr=await fetch('/api/'+t.id+'/uploads/'+uploadId+'/'+i+'/'+k,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:chunk});
            if(!cr.ok){let j={};try{j=await cr.json()}catch{}throw new Error(j.error||'A file chunk was rejected by the server. The hosting service may have a lower request limit.');}
            sent+=chunk.size; go.textContent='Uploading '+fmtSize(sent)+' / '+fmtSize(total);
          }
        }
        go.textContent='Processing...';
        r=await fetch('/api/'+t.id+'/uploads/'+uploadId+'/finish',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o)});
        uploadId=null;
        if(r.ok&&(r.headers.get('content-type')||'').includes('application/json')){
          const result=await r.clone().json();
          if(result.download_id){
            resultId=result.download_id; const parts=[]; let received=0;
            for(let k=0;k<result.chunk_count;k++){
              const dr=await fetch('/api/'+t.id+'/results/'+resultId+'/'+k);
              if(!dr.ok)throw new Error('The converted file could not be downloaded in chunks. Try again or use a smaller output format.');
              const part=await dr.blob(); parts.push(part); received+=part.size;
              go.textContent='Downloading '+fmtSize(received)+' / '+fmtSize(result.size);
            }
            await fetch('/api/'+t.id+'/results/'+resultId,{method:'DELETE'}); resultId=null;
            const blob=new Blob(parts,{type:result.mime});
            r=new Response(blob,{headers:{'Content-Type':result.mime,'X-Result-Name':encodeURIComponent(result.name)}});
          }
        }
      }
      if(r.status===413){
        let detail=''; try{const j=await r.clone().json();detail=j.error||''}catch{}
        throw new Error(detail||`Your server rejected the upload or converted file transfer. PocketKit allows up to ${Math.floor(MAX_UPLOAD_BYTES/1048576)} MB total, but the host may apply a lower per-request upload or download limit.`);
      }
      if((r.headers.get('content-type')||'').includes('application/json')){
        const j=await r.json(); if(!r.ok||j.error)throw new Error(j.error||'That did not work.'); showJson(j);
      }else{
        if(!r.ok)throw new Error('That did not work.');
        const blob=await r.blob(), name=decodeURIComponent(r.headers.get('X-Result-Name')||'result'), url=URL.createObjectURL(blob);
        const orig=files.reduce((s,f)=>s+f.size,0), delta=orig-blob.size;
        const sizeNote=t.id.includes('compress')?(delta>0?` | ${((delta/orig)*100).toFixed(1)}% smaller | ${fmtSize(delta)} saved from ${fmtSize(orig)}`:delta<0?` | ${((-delta/orig)*100).toFixed(1)}% larger | ${fmtSize(-delta)} added to ${fmtSize(orig)}`:` | No size change (${fmtSize(orig)})`):'';
        let prev=''; if(blob.type.startsWith('image/'))prev=`<img src="${url}" alt="Preview of ${esc(name)}">`; else if(blob.type==='application/pdf')prev=`<iframe src="${url}" title="Preview of ${esc(name)}"></iframe>`;
        res.innerHTML=`<div class="result"><b>${esc(name)}</b> | ${fmtSize(blob.size)}${sizeNote}<div class="bar"><a class="btn primary" href="${url}" download="${esc(name)}">Download</a></div>${prev}</div>`;
      }
    }catch(e){
      if(uploadId)fetch('/api/'+t.id+'/uploads/'+uploadId,{method:'DELETE'}).catch(()=>{});
      if(resultId)fetch('/api/'+t.id+'/results/'+resultId,{method:'DELETE'}).catch(()=>{});
      res.innerHTML=`<div class="result err">${esc(e.message)}</div>`
    }
    go.disabled=!files.length;go.textContent=t.cta;
  };
  function showJson(j){
    let h='<div class="result">';
    if(j.summary)h+='<dl>'+Object.entries(j.summary).map(([k,v])=>`<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')+'</dl>';
    if(j.table&&j.table.rows.length)h+=`<div class="tablewrap"><table><thead><tr>${j.table.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${j.table.rows.map(r=>`<tr>${r.map(c=>`<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    res.innerHTML=h+'</div>';
  }
  paint();
}
function toolPage(){
  const t=byId[PAGE.id]; document.title=t.name+' · PocketKit';
  store.set('pk.recent',[t.id,...recent().filter(x=>x!==t.id)].slice(0,12));
  return t.kind==='client'?clientTool(t):serverTool(t);
}
function notfound(){$('#app').innerHTML='<h1>Page not found</h1><p class="lede">That page doesn’t exist. <a href="/">Go to the home page</a>.</p>'}
function render(){nav();({home,category,saved,tool:toolPage,notfound}[PAGE.type])()}
render();
"""

SHELL = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><script>(function(){try{var t=JSON.parse(localStorage.getItem('pk.theme'));if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t);}catch(e){}})()</script><style>__CSS__</style></head>
<body>
<aside class="side">
  <a class="brand" href="/" aria-label="PocketKit home"><span class="mark"></span>PocketKit</a>
  <button class="sbtn" id="openSearch" type="button">Search tools <kbd id="kbd">Ctrl K</kbd></button>
  <button class="menu-toggle" id="menuToggle" type="button" aria-label="Open navigation menu" aria-expanded="false" aria-controls="nav"><span class="menu-bars" aria-hidden="true"><i></i><i></i><i></i></span><span>Menu</span></button>
  <nav id="nav" aria-label="Tool categories"></nav>
</aside>
<main id="app"></main>
<footer class="site-footer"><span>Developed by <strong>Sameer Mahato</strong></span></footer>
<div id="pal" hidden role="dialog" aria-label="Search tools"><div class="pbox"><input id="pin" type="text" placeholder="Search tools…" autocomplete="off" aria-label="Search tools"><ul id="plist"></ul></div></div>
<script>
const TOOLS=__TOOLS__, CATS=__CATS__, QUICK=__QUICK__, PAGE=__PAGE__;
</script>
<script>__JS__</script>
</body></html>"""


def _json(obj):
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def page(title, page_obj):
    html = (
        SHELL.replace("__TITLE__", title + " · PocketKit")
        .replace("__CSS__", CSS + "\n" + EXTRA_CSS)
        .replace("__TOOLS__", _json(public_tools()))
        .replace("__CATS__", _json(CATEGORIES))
        .replace("__QUICK__", _json(QUICK))
        .replace("__PAGE__", _json(page_obj))
        .replace("__JS__", JS + "\n" + EXTRA_JS)
        .replace("__MAX_UPLOAD_BYTES__", str(MAX_UPLOAD_BYTES))
    )
    response = make_response(html)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return page("Free file and text tools", {"type": "home"})


@app.get("/saved/")
def saved():
    return page("Saved", {"type": "saved"})


@app.get("/c/<cat>/")
def category(cat):
    names = {c[0]: c[1] for c in CATEGORIES}
    if cat not in names:
        abort(404)
    return page(names[cat], {"type": "category", "cat": cat})


@app.get("/tools/<tool_id>/")
def tool(tool_id):
    t = TOOL_INDEX.get(tool_id)
    if not t:
        abort(404)
    return page(t["name"], {"type": "tool", "id": tool_id})


def _process_files(tool_id, files, options):
    t = TOOL_INDEX.get(tool_id)
    if not t or t["kind"] != "server":
        abort(404)
    files = [(os.path.basename(name), data) for name, data in files if data]
    if not files:
        return jsonify(error="Add at least one file first."), 400
    if sum(len(data) for _, data in files) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        return jsonify(error=f"Selected files exceed PocketKit's {limit_mb} MB total upload limit."), 413
    try:
        result = t["handler"](files, options)
    except ToolError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        app.logger.exception("Tool %s failed", tool_id)
        return jsonify(error="Something went wrong while processing that file. Check that it isn't damaged."), 500
    if isinstance(result, File):
        response = make_response(result.data)
        response.headers["Content-Type"] = result.mime
        response.headers["X-Result-Name"] = quote(result.name)
        response.headers["Cache-Control"] = "no-store"
        return response
    return jsonify(result)


def _transfer_dir(kind, transfer_id):
    if not re.fullmatch(r"[0-9a-f]{32}", transfer_id or ""):
        return None
    return os.path.join(TRANSFER_ROOT, kind, transfer_id)


def _transfer_metadata(kind, transfer_id):
    directory = _transfer_dir(kind, transfer_id)
    if not directory:
        return None
    try:
        with open(os.path.join(directory, "metadata.json"), encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def _write_transfer_metadata(directory, metadata):
    os.makedirs(directory, exist_ok=True)
    temporary = os.path.join(directory, "metadata-" + uuid.uuid4().hex + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(metadata, stream)
    os.replace(temporary, os.path.join(directory, "metadata.json"))


def _remove_transfer(kind, transfer_id):
    directory = _transfer_dir(kind, transfer_id)
    if directory:
        shutil.rmtree(directory, ignore_errors=True)


def _transfer_entries(kind):
    root = os.path.join(TRANSFER_ROOT, kind)
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return [(name, _transfer_metadata(kind, name)) for name in names]


def _expire_upload_sessions(now=None):
    now = now or time.time()
    for kind in ("uploads", "results"):
        root = os.path.join(TRANSFER_ROOT, kind)
        try:
            names = os.listdir(root)
        except OSError:
            continue
        for name in names:
            directory = _transfer_dir(kind, name)
            if not directory or not os.path.isdir(directory):
                continue
            metadata = _transfer_metadata(kind, name)
            updated = metadata.get("updated", 0) if metadata else os.path.getmtime(directory)
            if now - updated > UPLOAD_SESSION_TTL:
                _remove_transfer(kind, name)


@app.post("/api/<tool_id>")
def api(tool_id):
    files = [
        (os.path.basename(f.filename or "file"), f.read())
        for f in request.files.getlist("files")
    ]
    return _process_files(tool_id, files, request.form.to_dict())


@app.post("/api/<tool_id>/uploads")
def start_upload(tool_id):
    tool = TOOL_INDEX.get(tool_id)
    if not tool or tool["kind"] != "server":
        abort(404)
    payload = request.get_json(silent=True) or {}
    entries = payload.get("files")
    if not isinstance(entries, list) or not entries or len(entries) > 100:
        return jsonify(error="Choose between 1 and 100 files."), 400
    if not tool["multiple"] and len(entries) > 1:
        return jsonify(error="This tool accepts one file at a time."), 400
    metadata, total = [], 0
    for item in entries:
        try:
            name = os.path.basename(str(item.get("name", "file")).replace("\\", "/")) or "file"
            size = int(item.get("size", -1))
        except (AttributeError, TypeError, ValueError):
            return jsonify(error="The upload details are invalid."), 400
        if size <= 0:
            return jsonify(error="One of the selected files is empty."), 400
        total += size
        metadata.append({"name": name, "size": size, "received": 0})
    if total > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        return jsonify(error=f"Selected files exceed PocketKit's {limit_mb} MB total upload limit."), 413

    os.makedirs(os.path.join(TRANSFER_ROOT, "uploads"), exist_ok=True)
    os.makedirs(os.path.join(TRANSFER_ROOT, "results"), exist_ok=True)
    now = time.time()
    with UPLOAD_LOCK:
        _expire_upload_sessions(now)
        active = [(name, meta) for name, meta in _transfer_entries("uploads") if meta]
        reserved = sum(meta.get("total", 0) for _, meta in active)
        if len(active) >= 8 or reserved + total > MAX_UPLOAD_BYTES:
            return jsonify(error="The upload queue is busy. Wait a moment and try again."), 429
        upload_id = uuid.uuid4().hex
        directory = _transfer_dir("uploads", upload_id)
        os.makedirs(directory, mode=0o700)
        _write_transfer_metadata(directory, {"tool": tool_id, "files": metadata, "total": total, "updated": now})
    return jsonify(upload_id=upload_id, chunk_size=UPLOAD_CHUNK_BYTES)


@app.route("/api/<tool_id>/uploads/<upload_id>/<int:file_index>/<int:chunk_index>", methods=["POST", "PUT"])
def receive_upload_chunk(tool_id, upload_id, file_index, chunk_index):
    if request.content_length and request.content_length > UPLOAD_CHUNK_BYTES:
        return jsonify(error="The upload chunk has an invalid size."), 400
    chunk = request.stream.read(UPLOAD_CHUNK_BYTES + 1)
    if not chunk or len(chunk) > UPLOAD_CHUNK_BYTES:
        return jsonify(error="The upload chunk has an invalid size."), 400

    with UPLOAD_LOCK:
        directory = _transfer_dir("uploads", upload_id)
        session = _transfer_metadata("uploads", upload_id)
        if session and time.time() - session["updated"] > UPLOAD_SESSION_TTL:
            _remove_transfer("uploads", upload_id)
            session = None
        if not directory or not session or session["tool"] != tool_id:
            return jsonify(error="This upload expired. Start it again."), 404
        if not 0 <= file_index < len(session["files"]):
            return jsonify(error="The upload file index is invalid."), 400
        current = session["files"][file_index]
        expected_count = (current["size"] + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
        expected_size = min(UPLOAD_CHUNK_BYTES, current["size"] - chunk_index * UPLOAD_CHUNK_BYTES)
        if not 0 <= chunk_index < expected_count:
            return jsonify(error="The upload chunk index is invalid."), 400
        chunk_path = os.path.join(directory, f"{file_index}-{chunk_index}.part")
        next_chunk = (current["received"] + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
        if chunk_index < next_chunk:
            if os.path.isfile(chunk_path) and os.path.getsize(chunk_path) == expected_size:
                return jsonify(received=current["received"], total=current["size"])
            return jsonify(error="The upload chunks arrived out of order."), 409
        if chunk_index != next_chunk:
            return jsonify(error="The upload chunks arrived out of order."), 409
        if len(chunk) != expected_size:
            return jsonify(error="An upload chunk was incomplete. Please retry."), 400
        try:
            with open(chunk_path, "xb") as stream:
                stream.write(chunk)
        except FileExistsError:
            if os.path.getsize(chunk_path) != expected_size:
                return jsonify(error="An upload chunk was incomplete. Please retry."), 400
        current["received"] += len(chunk)
        session["updated"] = time.time()
        _write_transfer_metadata(directory, session)
        received = current["received"]
    return jsonify(received=received, total=current["size"])


@app.post("/api/<tool_id>/uploads/<upload_id>/finish")
def finish_upload(tool_id, upload_id):
    directory = _transfer_dir("uploads", upload_id)
    session = _transfer_metadata("uploads", upload_id)
    if session and time.time() - session["updated"] > UPLOAD_SESSION_TTL:
        _remove_transfer("uploads", upload_id)
        session = None
    if not directory or not session or session["tool"] != tool_id:
        return jsonify(error="This upload expired. Start it again."), 404
    if any(file["received"] != file["size"] for file in session["files"]):
        return jsonify(error="The upload is incomplete. Send all chunks and try again."), 400

    files = []
    try:
        for file_index, file in enumerate(session["files"]):
            parts = []
            chunk_count = (file["size"] + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
            for chunk_index in range(chunk_count):
                chunk_path = os.path.join(directory, f"{file_index}-{chunk_index}.part")
                with open(chunk_path, "rb") as stream:
                    parts.append(stream.read())
            data = b"".join(parts)
            if len(data) != file["size"]:
                return jsonify(error="An uploaded file is incomplete. Start it again."), 400
            files.append((file["name"], data))

        options = request.get_json(silent=True) or {}
        response = make_response(_process_files(tool_id, files, options))
        if response.status_code != 200 or response.mimetype == "application/json":
            return response
        data = response.get_data()
        if len(data) <= UPLOAD_CHUNK_BYTES:
            return response

        result_id = uuid.uuid4().hex
        name = unquote(response.headers.get("X-Result-Name", "result"))
        result_dir = _transfer_dir("results", result_id)
        os.makedirs(result_dir, mode=0o700)
        with open(os.path.join(result_dir, "result.bin"), "wb") as stream:
            stream.write(data)
        _write_transfer_metadata(result_dir, {"tool": tool_id, "name": name, "mime": response.mimetype, "size": len(data), "updated": time.time()})
        return jsonify(download_id=result_id, name=name, mime=response.mimetype, size=len(data), chunk_count=(len(data) + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES)
    finally:
        _remove_transfer("uploads", upload_id)


@app.get("/api/<tool_id>/results/<result_id>/<int:chunk_index>")
def download_result_chunk(tool_id, result_id, chunk_index):
    result_dir = _transfer_dir("results", result_id)
    result = _transfer_metadata("results", result_id)
    if result and time.time() - result["updated"] > UPLOAD_SESSION_TTL:
        _remove_transfer("results", result_id)
        result = None
    if not result_dir or not result or result["tool"] != tool_id:
        return jsonify(error="This download expired. Run the conversion again."), 404
    start = chunk_index * UPLOAD_CHUNK_BYTES
    if start < 0 or start >= result["size"]:
        return jsonify(error="The download part is invalid."), 404
    try:
        with open(os.path.join(result_dir, "result.bin"), "rb") as stream:
            stream.seek(start)
            data = stream.read(min(UPLOAD_CHUNK_BYTES, result["size"] - start))
    except OSError:
        return jsonify(error="This download expired. Run the conversion again."), 404
    result["updated"] = time.time()
    _write_transfer_metadata(result_dir, result)
    return Response(data, mimetype="application/octet-stream", headers={"Cache-Control": "no-store", "Content-Length": str(len(data))})


@app.delete("/api/<tool_id>/results/<result_id>")
def cancel_result_download(tool_id, result_id):
    result = _transfer_metadata("results", result_id)
    if result and result["tool"] == tool_id:
        _remove_transfer("results", result_id)
    return "", 204


@app.delete("/api/<tool_id>/uploads/<upload_id>")
def cancel_upload(tool_id, upload_id):
    session = _transfer_metadata("uploads", upload_id)
    if session and session["tool"] == tool_id:
        _remove_transfer("uploads", upload_id)
    return "", 204


@app.errorhandler(413)
def upload_too_large(_):
    limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify(error=f"Upload exceeds PocketKit {limit_mb} MB per-request limit. Some hosts apply a lower limit before the app receives the file."), 413


@app.errorhandler(404)
def not_found(_):
    return page("Not found", {"type": "notfound"}), 404


if __name__ == "__main__":
    print(f"PocketKit is running with {len(TOOLS)} tools -> http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
