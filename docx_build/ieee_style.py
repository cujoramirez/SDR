"""Patch pandoc's reference.docx into IEEE conference styling."""
import re, zipfile

TNR = ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
       'w:eastAsia="Times New Roman" w:cs="Times New Roman"/>')

# styleId -> (pPr inner XML, rPr inner XML).  Sizes are half-points; indents/spacing twips.
SPECS = {
  'Normal':        ('<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
                    '<w:ind w:firstLine="200"/><w:jc w:val="both"/>',
                    '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'BodyText':      ('<w:spacing w:before="0" w:after="0"/><w:ind w:firstLine="200"/><w:jc w:val="both"/>',
                    '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'FirstParagraph':('<w:spacing w:before="0" w:after="0"/><w:ind w:firstLine="0"/><w:jc w:val="both"/>',
                    '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'Compact':       ('<w:spacing w:before="0" w:after="0"/><w:ind w:firstLine="0"/>',
                    '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'Title':         ('<w:spacing w:before="0" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="48"/><w:szCs w:val="48"/><w:b w:val="0"/><w:color w:val="000000"/>'),
  'Author':        ('<w:spacing w:before="0" w:after="60"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="22"/><w:szCs w:val="22"/><w:color w:val="000000"/>'),
  'Heading1':      ('<w:keepNext/><w:spacing w:before="240" w:after="120"/><w:ind w:firstLine="0"/>'
                    '<w:jc w:val="center"/><w:outlineLvl w:val="0"/>',
                    '<w:smallCaps/><w:b w:val="0"/><w:color w:val="000000"/>'
                    '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'Heading2':      ('<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:ind w:firstLine="0"/>'
                    '<w:jc w:val="left"/><w:outlineLvl w:val="1"/>',
                    '<w:i/><w:b w:val="0"/><w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'Heading3':      ('<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:ind w:firstLine="200"/>'
                    '<w:jc w:val="left"/><w:outlineLvl w:val="2"/>',
                    '<w:i/><w:b w:val="0"/><w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/>'),
  'Caption':       ('<w:spacing w:before="60" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'ImageCaption':  ('<w:spacing w:before="60" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'TableCaption':  ('<w:keepNext/><w:spacing w:before="60" w:after="60"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'Figure':        ('<w:spacing w:before="60" w:after="0"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'CaptionedFigure':('<w:spacing w:before="60" w:after="60"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'Bibliography':  ('<w:spacing w:before="0" w:after="0"/>'
                    '<w:ind w:left="260" w:hanging="260" w:firstLine="0"/><w:jc w:val="both"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
  'Table':         ('<w:spacing w:before="0" w:after="0"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>',
                    '<w:sz w:val="16"/><w:szCs w:val="16"/>'),
}


def patch_styles(xml):
    # force Times New Roman as the document default
    xml = re.sub(r'<w:rFonts[^>]*?w:asciiTheme="minorHAnsi"[^>]*?/>', TNR, xml)
    m = re.search(r'<w:docDefaults>.*?<w:rPr\s*>', xml, re.S)
    if m:
        xml = xml[:m.end()] + TNR + xml[m.end():]

    for sid, (ppr, rpr) in SPECS.items():
        m = re.search(r'<w:style [^>]*w:styleId="%s"\s*>.*?</w:style>' % sid, xml, re.S)
        if not m:
            print("  no such style:", sid)
            continue
        blk = m.group(0)
        new = re.sub(r'<w:pPr\s*/>|<w:pPr\s*>.*?</w:pPr>', '', blk, flags=re.S)
        new = re.sub(r'<w:rPr\s*/>|<w:rPr\s*>.*?</w:rPr>', '', new, flags=re.S)
        new = new.replace('</w:style>',
                          '<w:pPr>%s</w:pPr><w:rPr>%s%s</w:rPr></w:style>' % (ppr, TNR, rpr))
        xml = xml.replace(blk, new)
    return xml


def patch_verbatim(xml):
    """VerbatimChar is a character style: it carries rPr only, never pPr."""
    m = re.search(r'<w:style [^>]*w:styleId="VerbatimChar"\s*>.*?</w:style>', xml, re.S)
    if not m:
        return xml
    blk = m.group(0)
    new = re.sub(r'<w:rPr\s*/>|<w:rPr\s*>.*?</w:rPr>', '', blk, flags=re.S)
    new = new.replace('</w:style>',
        '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
        '<w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>')
    return xml.replace(blk, new)


def build_reference(src, dst):
    zin = zipfile.ZipFile(src)
    items = {n: zin.read(n) for n in zin.namelist()}
    items['word/styles.xml'] = patch_verbatim(patch_styles(items['word/styles.xml'].decode())).encode()
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, d in items.items():
            z.writestr(n, d)
    return dst


if __name__ == '__main__':
    import sys
    print("wrote", build_reference(sys.argv[1], sys.argv[2]))
