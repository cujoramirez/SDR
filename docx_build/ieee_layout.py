"""Post-process a pandoc DOCX into IEEE two-column page layout.

IEEE A4 conference geometry (IC2IE template), see constants below.
The title block spans both columns, so the document needs two sections:
section 1 (title + authors) single column, section 2 (abstract onward) two columns.
"""
import re, sys, zipfile

IN = 1440
PT = 20                       # twips per point

# Geometry lifted from the IC2IE A4 template (conference-template-a4.docx):
# A4 595.30 x 841.90 pt; body sections top 54pt, bottom 72pt, sides 45.35pt,
# two columns with an 18pt gutter.
PGW, PGH = 11906, 16838       # A4 in twips
MAR_T, MAR_B, MAR_S = 54 * PT, 72 * PT, int(45.35 * PT)
GUTTER = 18 * PT

PGSZ = '<w:pgSz w:w="%d" w:h="%d" w:code="9"/>' % (PGW, PGH)
PGMAR = ('<w:pgMar w:top="%d" w:right="%d" w:bottom="%d" w:left="%d" '
         'w:header="720" w:footer="720" w:gutter="0"/>' % (MAR_T, MAR_S, MAR_B, MAR_S))
COLS2 = '<w:cols w:num="2" w:space="%d" w:equalWidth="1"/>' % GUTTER
COLS1 = '<w:cols w:num="1" w:space="0"/>'

# usable column width, everything below is sized against it
COLW = (PGW - 2 * MAR_S - GUTTER) // 2

# w:type must precede w:pgSz in OOXML; "continuous" keeps the break off a new page.
CONT = '<w:type w:val="continuous"/>'
SECT2 = '<w:sectPr>' + CONT + PGSZ + PGMAR + COLS2 + '</w:sectPr>'
SECT1 = '<w:sectPr>' + CONT + PGSZ + PGMAR + COLS1 + '</w:sectPr>'


def paragraphs(xml):
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r'<w:p\b.*?</w:p>', xml, re.S)]


def text_of(p):
    return ''.join(re.findall(r'<w:t(?:\s[^>]*)?>(.*?)</w:t>', p, re.S))


def set_runs(p, extra):
    """Force extra rPr onto every run in a paragraph."""
    def fix(m):
        run = m.group(0)
        if '<w:rPr>' in run:
            return run.replace('<w:rPr>', '<w:rPr>' + extra, 1)
        return run.replace('<w:r>', '<w:r><w:rPr>' + extra + '</w:rPr>', 1)
    return re.sub(r'<w:r>.*?</w:r>', fix, p, flags=re.S)


def process(path):
    zin = zipfile.ZipFile(path)
    items = {n: zin.read(n) for n in zin.namelist()}
    xml = items['word/document.xml'].decode()

    # 1. body-level section: two columns
    xml = re.sub(r'<w:sectPr\b.*?</w:sectPr>', SECT2, xml, flags=re.S)
    if '<w:sectPr>' not in xml:
        xml = xml.replace('</w:body>', SECT2 + '</w:body>')

    # 2. find the last Author-styled paragraph; end section 1 there (single column)
    paras = paragraphs(xml)
    last_author = None
    for st, en, p in paras:
        if 'w:val="Author"' in p:
            last_author = (st, en, p)
    if last_author:
        st, en, p = last_author
        if '<w:pPr>' in p:
            newp = p.replace('<w:pPr>', '<w:pPr>' + SECT1, 1)
        else:
            newp = p.replace('<w:p>', '<w:p><w:pPr>' + SECT1 + '</w:pPr>', 1)
        xml = xml[:st] + newp + xml[en:]
    else:
        print("  WARNING: no Author paragraph; title block will not span columns")

    # 3. abstract and index terms: IEEE prints these at 9pt bold
    out, cursor = [], 0
    for st, en, p in paragraphs(xml):
        t = text_of(p)
        if t.startswith('Abstract—') or t.startswith('Index Terms—'):
            extra = '<w:b/><w:sz w:val="18"/><w:szCs w:val="18"/>'
            if t.startswith('Index Terms'):
                extra += '<w:i/>'
            newp = set_runs(p, extra)
            newp = re.sub(r'<w:ind w:firstLine="[^"]*"/>', '', newp)
            out.append(xml[cursor:st]); out.append(newp); cursor = en
    out.append(xml[cursor:])
    xml = ''.join(out)

    # 4. tables: force them inside the column and drop to 8pt
    def fit_table(m):
        t = m.group(0)
        grid = re.search(r'<w:tblGrid>.*?</w:tblGrid>', t, re.S)
        if grid:
            ncols = len(re.findall(r'<w:gridCol w:w="(\d+)"', grid.group(0)))
            # width by longest word in each column, so headers stop breaking mid-word
            need = [1] * ncols
            for r in re.findall(r'<w:tr\b.*?</w:tr>', t, re.S):
                for i, c in enumerate(re.findall(r'<w:tc>.*?</w:tc>', r, re.S)[:ncols]):
                    txt = ''.join(re.findall(r'<w:t(?:\s[^>]*)?>(.*?)</w:t>', c, re.S))
                    longest = max([len(w) for w in txt.split()] or [1])
                    need[i] = max(need[i], min(longest + 1, 22))
            total = sum(need) or 1
            MINW = 700                      # ~0.49in; narrower and "Def.%" breaks after the period
            scaled = [int(w * COLW / total) for w in need]
            for i, w in enumerate(scaled):   # lift narrow columns, bill it to the widest
                if w < MINW:
                    scaled[max(range(len(scaled)), key=lambda k: scaled[k])] -= MINW - w
                    scaled[i] = MINW
            scaled[-1] += COLW - sum(scaled)
            newgrid = '<w:tblGrid>' + ''.join('<w:gridCol w:w="%d"/>' % w for w in scaled) + '</w:tblGrid>'
            t = t.replace(grid.group(0), newgrid)
            # cell widths must agree with the grid under fixed layout
            idx = [0]
            def cellw(mm):
                i = idx[0] % len(scaled)
                idx[0] += 1
                body = re.sub(r'<w:tcW[^>]*/>', '', mm.group(0))
                return body.replace('<w:tcPr>', '<w:tcPr><w:tcW w:w="%d" w:type="dxa"/>' % scaled[i], 1)
            t = re.sub(r'<w:tcPr>.*?</w:tcPr>', cellw, t, flags=re.S)
        tblpr = ('<w:tblW w:w="%d" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
                 '<w:tblCellMar><w:left w:w="43" w:type="dxa"/><w:right w:w="43" w:type="dxa"/>'
                 '</w:tblCellMar>' % COLW)
        if '<w:tblPr>' in t:
            t = re.sub(r'<w:tblW[^>]*/>|<w:tblLayout[^>]*/>', '', t)
            t = t.replace('<w:tblPr>', '<w:tblPr>' + tblpr, 1)
        else:
            t = t.replace('<w:tbl>', '<w:tbl><w:tblPr>' + tblpr + '</w:tblPr>', 1)
        t = re.sub(r'<w:ind w:firstLine="[^"]*"/>', '', t)   # no paragraph indent inside cells
        return set_runs(t, '<w:sz w:val="16"/><w:szCs w:val="16"/>')

    xml = re.sub(r'<w:tbl>.*?</w:tbl>', fit_table, xml, flags=re.S)

    # 5. images: pandoc keeps native pixel size, which overflows the column and gets clipped
    MAXW = int(COLW / 1440 * 914400 * 0.98)   # EMU, a shade under the column

    def scale(m):
        tag, cx, cy = m.group(1), int(m.group(2)), int(m.group(3))
        if cx <= MAXW:
            return m.group(0)
        return '<%s cx="%d" cy="%d"' % (tag, MAXW, int(cy * MAXW / cx))

    xml = re.sub(r'<(wp:extent|a:ext) cx="(\d+)" cy="(\d+)"', scale, xml)

    # 6. tables: stop rows breaking, and hold each table in one column
    def hold(m):
        t = m.group(0)
        rows = re.findall(r'<w:tr\b.*?</w:tr>', t, re.S)
        for i, r in enumerate(rows):
            new = r
            if '<w:trPr>' in new:
                new = new.replace('<w:trPr>', '<w:trPr><w:cantSplit/>', 1)
            else:
                new = re.sub(r'(<w:tr\b[^>]*>)', r'\1<w:trPr><w:cantSplit/></w:trPr>', new, count=1)
            if i < len(rows) - 1:      # keep every row but the last with the one after it
                new = re.sub(r'<w:pPr>', '<w:pPr><w:keepNext/>', new)
            t = t.replace(r, new, 1)
        return t

    xml = re.sub(r'<w:tbl>.*?</w:tbl>', hold, xml, flags=re.S)

    # 7. OMML equations inherit a larger default; pin them to body size
    def math_size(m):
        run = m.group(0)
        if '<w:rPr>' in run:
            return run.replace('<w:rPr>', '<w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/>', 1)
        return run.replace('<m:r>', '<m:r><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>', 1)

    xml = re.sub(r'<m:r>.*?</m:r>', math_size, xml, flags=re.S)

    items['word/document.xml'] = xml.encode()
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, d in items.items():
            z.writestr(n, d)
    return path


if __name__ == '__main__':
    for f in sys.argv[1:]:
        process(f)
        print("laid out:", f)
