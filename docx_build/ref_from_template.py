"""Build a pandoc reference.docx directly from the IC2IE IEEE A4 template.

Pandoc applies a fixed set of style IDs (BodyText, FirstParagraph, Compact,
ImageCaption, TableCaption, Bibliography, Title, Heading1-9, VerbatimChar...).
The IEEE template names its styles differently (papertitle, figurecaption,
references, tablehead...). This grafts pandoc's IDs onto the template's own
formatting, so the look comes from the template rather than a reconstruction.
"""
import re, sys, zipfile

# pandoc styleId -> (display name, template style to copy formatting from, keep its numbering?)
# Numbering is kept where the template supplies the label (Fig. 1., TABLE I., I. SECTION)
# and dropped where citeproc already writes the number (bibliography entries).
ALIAS = [
    ('Title',           'paper title',        'papertitle',    True),
    ('FirstParagraph',  'First Paragraph',    'BodyText',      True),
    ('Compact',         'Compact',            'BodyText',      True),
    ('ImageCaption',    'Image Caption',      'figurecaption', True),
    ('TableCaption',    'Table Caption',      'tablehead',     True),
    ('Caption',         'Caption',            'figurecaption', True),
    ('Bibliography',    'Bibliography',       'references',    False),
    ('Figure',          'Figure',             'Affiliation',   True),
    ('CaptionedFigure', 'Captioned Figure',   'Affiliation',   True),
    ('Table',           'Table',              'tablecopy',     True),
    ('FootnoteText',    'footnote text',      'footnote',      True),
    ('BlockText',       'Block Text',         'BodyText',      True),
    ('DefinitionTerm',  'Definition Term',    'BodyText',      True),
    ('Definition',      'Definition',         'BodyText',      True),
    ('SectionNumber',   'Section Number',     'BodyText',      True),
    ('Subtitle',        'Subtitle',           'papersubtitle', True),
    ('Author',          'Author',             'Author',        True),
    ('AbstractTitle',   'Abstract Title',     'Abstract',      True),
    ('Heading6',        'heading 6',          'Heading3',      True),
    ('Heading7',        'heading 7',          'Heading3',      True),
    ('Heading8',        'heading 8',          'Heading3',      True),
    ('Heading9',        'heading 9',          'Heading3',      True),
]

# Paragraph properties forced on specific aliases after copying.
OVERRIDE = {
    # body paragraphs: template BodyText already justifies; kill the first-line indent
    'FirstParagraph': '<w:ind w:firstLine="0pt"/>',
    # table cells: no indent, no extra leading, and never inherit Normal's centring
    'Compact': '<w:ind w:firstLine="0pt"/><w:spacing w:before="0pt" w:after="0pt" w:line="240" '
               'w:lineRule="auto"/><w:jc w:val="start"/>',
    'Table': '<w:ind w:firstLine="0pt"/><w:spacing w:before="0pt" w:after="0pt"/>',
    'Bibliography': '<w:ind w:left="13pt" w:hanging="13pt" w:firstLine="0pt"/>',
    'Figure': '<w:spacing w:before="4pt" w:after="0pt"/>',
    'CaptionedFigure': '<w:spacing w:before="4pt" w:after="4pt"/>',
}

VERBATIM = ('<w:style w:type="character" w:customStyle="1" w:styleId="VerbatimChar">'
            '<w:name w:val="Verbatim Char"/>'
            '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
            '<w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>')

HYPERLINK = ('<w:style w:type="character" w:styleId="Hyperlink">'
             '<w:name w:val="Hyperlink"/><w:rPr><w:color w:val="000000"/></w:rPr></w:style>')

FOOTREF = ('<w:style w:type="character" w:styleId="FootnoteReference">'
           '<w:name w:val="footnote reference"/><w:rPr><w:vertAlign w:val="superscript"/>'
           '</w:rPr></w:style>')


def grab(xml, sid):
    m = re.search(r'<w:style [^>]*w:styleId="%s"\s*>.*?</w:style>' % re.escape(sid), xml, re.S)
    return m.group(0) if m else None


def inner(block, tag):
    m = re.search(r'<w:%s\s*>(.*?)</w:%s>' % (tag, tag), block, re.S)
    return m.group(1) if m else ''


def build(src, dst):
    zin = zipfile.ZipFile(src)
    items = {n: zin.read(n) for n in zin.namelist()}
    xml = items['word/styles.xml'].decode()

    added = []
    for sid, name, source, keepnum in ALIAS:
        if grab(xml, sid):
            continue                      # template already defines it (Author, Heading1-3...)
        base = grab(xml, source)
        if base is None:
            print("  template lacks", source, "-> skipping", sid)
            continue
        ppr, rpr = inner(base, 'pPr'), inner(base, 'rPr')
        if not keepnum:
            ppr = re.sub(r'<w:numPr>.*?</w:numPr>', '', ppr, flags=re.S)
        if sid in OVERRIDE:
            ppr = re.sub(r'<w:numPr>.*?</w:numPr>', '', ppr, flags=re.S) + OVERRIDE[sid]
        xml = xml.replace('</w:styles>',
                          '<w:style w:type="paragraph" w:customStyle="1" w:styleId="%s">'
                          '<w:name w:val="%s"/><w:qFormat/><w:pPr>%s</w:pPr><w:rPr>%s</w:rPr>'
                          '</w:style></w:styles>' % (sid, name, ppr, rpr))
        added.append(sid)

    for extra, sid in ((VERBATIM, 'VerbatimChar'), (HYPERLINK, 'Hyperlink'),
                       (FOOTREF, 'FootnoteReference')):
        if not grab(xml, sid):
            xml = xml.replace('</w:styles>', extra + '</w:styles>')
            added.append(sid)

    items['word/styles.xml'] = xml.encode()

    # the template's title-page footer carries IEEE boilerplate; IC2IE forbids footers
    doc = items['word/document.xml'].decode()
    doc = re.sub(r'<w:footerReference[^>]*/>', '', doc)
    doc = re.sub(r'<w:headerReference[^>]*/>', '', doc)
    items['word/document.xml'] = doc.encode()

    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, d in items.items():
            z.writestr(n, d)
    print("  grafted:", ", ".join(added))
    return dst


if __name__ == '__main__':
    print("wrote", build(sys.argv[1], sys.argv[2]))
