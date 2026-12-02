"""
slide_designer.py - turns a simple outline into a clean, professional PowerPoint.

The AI only supplies content; all layout, colours and fonts are handled here.
Used by python_runner_mcp.py (tool: make_presentation), or directly:

    from slide_designer import build_deck
    build_deck({"title": "...", "slides": [...]}, "out.pptx")
"""

import math
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

THEMES = {
    "navy":     {"dark": "0B1F3A", "accent": "2F80ED", "accent2": "56CCF2", "soft": "EAF2FD"},
    "teal":     {"dark": "0F2E2E", "accent": "14A38B", "accent2": "7FDBCA", "soft": "E6F6F3"},
    "charcoal": {"dark": "1F2328", "accent": "E8743B", "accent2": "F2B880", "soft": "FCEFE6"},
    "purple":   {"dark": "221A3D", "accent": "7B61FF", "accent2": "B9A9FF", "soft": "EFEBFF"},
}
TEXT, MUTED, LINE, BG, WHITE = "1F2937", "6B7280", "E5E7EB", "F7F8FA", "FFFFFF"
FONT, FONT_BOLD = "Segoe UI", "Segoe UI Semibold"
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


# ---------- low-level helpers ----------

def alpha(shape, percent):
    """Make a shape's solid fill partly transparent (percent = opacity)."""
    from pptx.oxml.ns import qn
    clr = shape.fill._xPr.find(qn("a:solidFill"))[0]
    a = clr.makeelement(qn("a:alpha"), {"val": str(int(percent * 1000))})
    clr.append(a)
    return shape

def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def fit_size(lines, w_in, h_in, start, minimum, spacing=1.25, para_gap=0.35):
    """Largest font size (pt) at which the lines fit in the box (rough estimate)."""
    size = start
    while size > minimum:
        chars_per_line = max(8, (w_in * 72) / (size * 0.52))
        n = sum(max(1, math.ceil(len(t) / chars_per_line)) for t in lines)
        height = (n * size * spacing + len(lines) * size * para_gap) / 72
        if height <= h_in:
            return size
        size -= 1
    return minimum


def text(slide, x, y, w, h, content, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    parts = content if isinstance(content, list) else [content]
    for i, line in enumerate(parts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = str(line)
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
        r.font.name = font or (FONT_BOLD if bold else FONT)
    return tb


def bullets(slide, x, y, w, h, items, theme, start=20, minimum=12, color=TEXT):
    """Bullet list. Items starting with '- ' or '  ' become sub-bullets."""
    items = [str(i) for i in items if str(i).strip()]
    clean = [i.lstrip(" -•").strip() for i in items]
    size = fit_size(clean, w - 0.4, h, start, minimum)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, raw in enumerate(items):
        sub = raw.startswith(("- ", "  ", "\t"))
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(size * 0.45)
        p.level = 1 if sub else 0
        mark = p.add_run()
        mark.text = ("–  " if sub else "●  ")
        mark.font.size = Pt(size * (0.8 if sub else 0.55))
        mark.font.color.rgb = rgb(MUTED if sub else theme["accent"])
        mark.font.name = FONT
        r = p.add_run()
        body = raw.lstrip(" -•\t").strip()
        # "Label: detail" -> bold label
        if ":" in body and body.index(":") < 40 and not sub:
            label, rest = body.split(":", 1)
            r.text = label + ":"
            r.font.bold = True
            r.font.name = FONT_BOLD
            r2 = p.add_run()
            r2.text = rest
            for rr in (r, r2):
                rr.font.size = Pt(size if not sub else size - 2)
                rr.font.color.rgb = rgb(color if not sub else MUTED)
            r2.font.name = FONT
        else:
            r.text = body
            r.font.size = Pt(size if not sub else size - 2)
            r.font.color.rgb = rgb(color if not sub else MUTED)
            r.font.name = FONT
    return tb


def header(slide, title, theme, kicker=None):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    rect(slide, 0, 0, 0.18, H, theme["accent"])
    y = 0.45
    if kicker:
        text(slide, 0.7, 0.35, 10, 0.35, kicker.upper(), 12, theme["accent"], bold=True)
        y = 0.65
    size = fit_size([title], 11.8, 0.55, 32, 24)          # try one line first
    th = 0.7
    if fit_size([title], 11.8, 0.55, 32, 24) == 24 and len(title) * 24 * 0.52 / 72 > 11.8:
        size, th = fit_size([title], 11.8, 1.1, 28, 20), 1.15   # allow two lines
    text(slide, 0.7, y, 11.8, th, title, size, theme["dark"], bold=True, anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, 0.72, y + th + 0.08, 1.1, 0.06, theme["accent"])
    return y + th + 0.45


def footer(slide, deck_title, number, theme):
    rect(slide, 0.7, H - 0.55, W - 1.4, 0.01, LINE)
    text(slide, 0.7, H - 0.48, 9, 0.3, deck_title, 10, MUTED)
    text(slide, W - 1.7, H - 0.48, 1.0, 0.3, str(number), 10, MUTED, align=PP_ALIGN.RIGHT)


def callout(slide, x, y, w, h, label, body, theme):
    rect(slide, x, y, w, h, theme["soft"], MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(slide, x, y + 0.2, 0.07, h - 0.4, theme["accent"])
    text(slide, x + 0.3, y + 0.2, w - 0.5, 0.35, label.upper(), 11, theme["accent"], bold=True)
    size = fit_size([body], w - 0.6, h - 0.8, 18, 11)
    text(slide, x + 0.3, y + 0.6, w - 0.5, h - 0.75, body, size, theme["dark"])


# ---------- slide types ----------

def s_title(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(theme["dark"])
    rect(s, 0, H - 0.25, W, 0.25, theme["accent"])
    alpha(rect(s, W - 4.6, -1.6, 6.0, 6.0, theme["accent"], MSO_SHAPE.OVAL), 35)
    alpha(rect(s, W - 2.9, 3.0, 2.6, 2.6, theme["accent2"], MSO_SHAPE.OVAL), 30)
    rect(s, 0.9, 2.35, 1.2, 0.08, theme["accent2"])
    t = d.get("title") or deck
    size = fit_size([t], 8.3, 1.9, 44, 28)
    text(s, 0.9, 2.55, 8.3, 2.0, t, size, WHITE, bold=True, anchor=MSO_ANCHOR.TOP)
    if d.get("subtitle"):
        text(s, 0.9, 4.6, 8.3, 1.0, d["subtitle"], 20, "C9D3E3")
    if d.get("note"):
        text(s, 0.9, H - 1.0, 8, 0.4, d["note"], 12, "9FB0C8")
    return s


def s_section(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(theme["dark"])
    num = d.get("number") or ""
    text(s, 0.9, 2.0, 3, 1.4, str(num).zfill(2) if str(num).isdigit() else str(num), 72,
         theme["accent2"], bold=True)
    text(s, 0.9, 3.5, 10.5, 1.3, d.get("title", ""), 40, WHITE, bold=True)
    if d.get("subtitle"):
        text(s, 0.9, 4.7, 10.5, 0.8, d["subtitle"], 18, "C9D3E3")
    rect(s, 0, H - 0.25, W, 0.25, theme["accent"])
    return s


def s_bullets(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    items = d.get("bullets") or []
    if d.get("takeaway"):
        bullets(s, 0.75, top, 7.6, H - top - 0.8, items, theme)
        callout(s, 8.75, top, 3.9, min(3.6, H - top - 0.9), d.get("takeaway_label", "Key takeaway"),
                d["takeaway"], theme)
    else:
        bullets(s, 0.75, top, 11.6, H - top - 0.8, items, theme, start=22)
    footer(s, deck, n, theme)
    return s


def s_compare(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    verdict = d.get("verdict")
    bottom = H - 0.8 - (0.95 if verdict else 0)
    colw, gap = 5.75, 0.35
    for i, side in enumerate(("left", "right")):
        x = 0.75 + i * (colw + gap)
        head_fill = "4B5563" if i == 0 else theme["accent"]
        rect(s, x, top, colw, bottom - top, BG, MSO_SHAPE.ROUNDED_RECTANGLE)
        rect(s, x, top, colw, 0.65, head_fill, MSO_SHAPE.ROUNDED_RECTANGLE)
        rect(s, x, top + 0.4, colw, 0.25, head_fill)
        text(s, x + 0.3, top + 0.08, colw - 0.6, 0.5, d.get(f"{side}_title", side.title()), 18, WHITE,
             bold=True, anchor=MSO_ANCHOR.MIDDLE)
        bullets(s, x + 0.3, top + 0.85, colw - 0.6, bottom - top - 1.0, d.get(side) or [], theme,
                start=17, minimum=11)
    if verdict:
        y = H - 1.6
        rect(s, 0.75, y, W - 1.5, 0.75, theme["soft"], MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, 1.0, y + 0.08, 1.6, 0.6, "VERDICT", 12, theme["accent"], bold=True, anchor=MSO_ANCHOR.MIDDLE)
        size = fit_size([verdict], W - 4.0, 0.6, 16, 11)
        text(s, 2.5, y + 0.08, W - 3.5, 0.6, verdict, size, theme["dark"], anchor=MSO_ANCHOR.MIDDLE)
    footer(s, deck, n, theme)
    return s


def s_cards(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    cards = (d.get("cards") or [])[:6]
    k = len(cards) or 1
    cols = k if k <= 3 else math.ceil(k / 2)
    rows = 1 if k <= 3 else 2
    gap = 0.3
    cw = (W - 1.5 - gap * (cols - 1)) / cols
    ch = (H - top - 0.85 - gap * (rows - 1)) / rows
    bodies = [str(c.get("text", "")) for c in cards]
    bsize = min(fit_size([b], cw - 0.6, ch - 1.5, 16, 10) for b in bodies) if bodies else 14
    for i, c in enumerate(cards):
        r, col = divmod(i, cols)
        x, y = 0.75 + col * (cw + gap), top + r * (ch + gap)
        rect(s, x, y, cw, ch, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE, line=LINE)
        rect(s, x, y, cw, 0.08, theme["accent"])
        circ = rect(s, x + 0.3, y + 0.35, 0.6, 0.6, theme["soft"], MSO_SHAPE.OVAL)
        text(s, x + 0.3, y + 0.35, 0.6, 0.6, c.get("icon") or str(i + 1), 16, theme["accent"], bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        hs = fit_size([c.get("heading", "")], cw - 0.6, 0.5, 18, 12)
        text(s, x + 0.3, y + 1.1, cw - 0.6, 0.55, c.get("heading", ""), hs, theme["dark"], bold=True)
        text(s, x + 0.3, y + 1.65, cw - 0.6, ch - 1.8, c.get("text", ""), bsize, MUTED)
    footer(s, deck, n, theme)
    return s


def s_table(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    cols = d.get("columns") or []
    rows = d.get("rows") or []
    if not cols:
        footer(s, deck, n, theme)
        return s
    nrows = len(rows) + 1
    h = min(H - top - 0.9, 0.7 * nrows)
    gt = s.shapes.add_table(nrows, len(cols), Inches(0.75), Inches(top), Inches(W - 1.5), Inches(h)).table
    longest = max([len(str(c)) for r in rows for c in r] + [10])
    size = 16 if longest < 40 and nrows <= 6 else 13 if nrows <= 9 else 11
    for j, c in enumerate(cols):
        cell = gt.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(theme["dark"])
        cell.text = str(c)
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.name = Pt(size), True, FONT_BOLD
        run.font.color.rgb = rgb(WHITE)
    for i, r in enumerate(rows, start=1):
        for j in range(len(cols)):
            cell = gt.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(BG if i % 2 == 0 else WHITE)
            cell.text = str(r[j]) if j < len(r) else ""
            run = cell.text_frame.paragraphs[0].runs[0] if cell.text_frame.paragraphs[0].runs else None
            if run:
                run.font.size, run.font.name = Pt(size), (FONT_BOLD if j == 0 else FONT)
                run.font.bold = j == 0
                run.font.color.rgb = rgb(TEXT)
    footer(s, deck, n, theme)
    return s


def s_steps(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    steps = (d.get("steps") or [])[:6]
    k = len(steps) or 1
    gap = 0.25
    sw = (W - 1.5 - gap * (k - 1)) / k
    y = top + max(0.3, (H - top - 0.9 - 4.3) / 2)
    rect(s, 0.75 + sw / 2, y + 0.3, (W - 1.5) - sw, 0.05, LINE)
    texts = [str(st.get("text", "")) for st in steps]
    bsize = min(fit_size([t], sw - 0.2, 2.6, 15, 10) for t in texts) if texts else 14
    for i, st in enumerate(steps):
        x = 0.75 + i * (sw + gap)
        rect(s, x + sw / 2 - 0.32, y, 0.64, 0.64, theme["accent"], MSO_SHAPE.OVAL)
        text(s, x + sw / 2 - 0.32, y, 0.64, 0.64, str(i + 1), 18, WHITE, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, y + 0.9, sw, 0.6, st.get("heading", ""), 17, theme["dark"], bold=True, align=PP_ALIGN.CENTER)
        text(s, x, y + 1.5, sw, 2.8, st.get("text", ""), bsize, MUTED, align=PP_ALIGN.CENTER)
    footer(s, deck, n, theme)
    return s


def s_stats(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top = header(s, d.get("title", ""), theme, d.get("kicker"))
    stats = (d.get("stats") or [])[:4]
    k = len(stats) or 1
    gap = 0.3
    sw = (W - 1.5 - gap * (k - 1)) / k
    for i, st in enumerate(stats):
        x = 0.75 + i * (sw + gap)
        rect(s, x, top + 0.3, sw, 3.2, theme["soft"], MSO_SHAPE.ROUNDED_RECTANGLE)
        vs = fit_size([str(st.get("value", ""))], sw - 0.4, 1.2, 54, 28)
        text(s, x + 0.2, top + 0.6, sw - 0.4, 1.3, st.get("value", ""), vs, theme["accent"], bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.2, top + 2.0, sw - 0.4, 1.3, st.get("label", ""), 15, theme["dark"], align=PP_ALIGN.CENTER)
    if d.get("note"):
        text(s, 0.75, top + 3.8, W - 1.5, 0.8, d["note"], 14, MUTED)
    footer(s, deck, n, theme)
    return s


def s_closing(prs, d, deck, theme, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(theme["dark"])
    text(s, 0.9, 0.8, 11, 0.9, d.get("title", "Summary"), 36, WHITE, bold=True)
    rect(s, 0.92, 1.75, 1.1, 0.06, theme["accent2"])
    items = d.get("bullets") or []
    y = 2.2
    each = min(1.0, (H - 3.0) / max(1, len(items)))
    for i, it in enumerate(items[:6]):
        rect(s, 0.9, y + i * each, 0.5, 0.5, theme["accent"], MSO_SHAPE.OVAL)
        text(s, 0.9, y + i * each, 0.5, 0.5, str(i + 1), 16, WHITE, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        size = fit_size([str(it)], 10.5, each - 0.1, 20, 12)
        text(s, 1.65, y + i * each, 10.5, each, it, size, "E5ECF6", anchor=MSO_ANCHOR.TOP)
    rect(s, 0, H - 0.25, W, 0.25, theme["accent"])
    return s


TYPES = {"title": s_title, "section": s_section, "bullets": s_bullets, "compare": s_compare,
         "cards": s_cards, "table": s_table, "steps": s_steps, "stats": s_stats,
         "closing": s_closing, "summary": s_closing}


def build_deck(spec, path):
    theme = THEMES.get(str(spec.get("theme", "navy")).lower(), THEMES["navy"])
    deck = spec.get("title", "Presentation")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slides = list(spec.get("slides") or [])
    if not slides or slides[0].get("type") != "title":
        slides.insert(0, {"type": "title", "title": deck, "subtitle": spec.get("subtitle", ""),
                          "note": spec.get("note", "")})
    for n, d in enumerate(slides, start=1):
        kind = str(d.get("type", "bullets")).lower()
        if kind not in TYPES:
            kind = "cards" if d.get("cards") else "compare" if d.get("left") else \
                   "table" if d.get("rows") else "bullets"
        TYPES[kind](prs, d, deck, theme, n)
    prs.save(path)
    return len(slides)
