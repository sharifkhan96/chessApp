"""Build reference.docx (styles for the no-TeX build) from pandoc's default."""
import re, subprocess, sys, zipfile, io
import tempfile, os
tmp = os.path.join(tempfile.mkdtemp(), 'default-reference.docx')
subprocess.run(['pandoc', '-o', tmp, '--print-default-data-file', 'reference.docx'], check=True)
zin = zipfile.ZipFile(tmp); zout = zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED)
def in_style(x, style_id, pattern, repl):
    return re.sub(r'(<w:style [^>]*w:styleId="%s">(?:(?!</w:style>).)*?)%s' % (style_id, pattern), r'\g<1>' + repl, x, count=1, flags=re.S)
for item in zin.infolist():
    data = zin.read(item.filename)
    if item.filename == 'word/styles.xml':
        x = data.decode('utf8')
        x = re.sub(r'(<w:rPrDefault>(?:(?!</w:rPrDefault>).)*?<w:sz w:val=")24(")', r'\g<1>22\2', x, count=1, flags=re.S)
        x = re.sub(r'(<w:rPrDefault>(?:(?!</w:rPrDefault>).)*?<w:szCs w:val=")24(")', r'\g<1>22\2', x, count=1, flags=re.S)
        # keep a table and its caption on one page
        for sid in ('Compact', 'TableCaption'):
            x = in_style(x, sid, r'<w:pPr>', '<w:pPr><w:keepNext/>')
        # small text inside tables (pandoc gives table cells the Compact style)
        x = in_style(x, 'Compact', r'</w:pPr>', '</w:pPr><w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>')
        for sid in ('BodyText', 'FirstParagraph'):
            x = in_style(x, sid, r'<w:spacing w:before="180" w:after="180" ?/>', '<w:spacing w:before="0" w:after="120"/>')
        for sid, sz in (('Heading1', 30), ('Heading2', 26), ('Heading3', 24)):
            x = in_style(x, sid, r'<w:sz w:val="\d+" ?/>', '<w:sz w:val="%d"/>' % sz)
        for sid in ('Heading1', 'Heading2', 'Heading3', 'Heading4', 'Title', 'Subtitle'):
            x = in_style(x, sid, r'<w:color [^>]*/>', '<w:color w:val="000000"/>')
        data = x.encode('utf8')
    if item.filename == 'word/document.xml':
        x = data.decode('utf8')
        sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1247" w:right="1247" w:bottom="1247" w:left="1247" w:header="708" w:footer="708" w:gutter="0"/>'
                '<w:cols w:space="708"/><w:docGrid w:linePitch="360"/></w:sectPr>')
        x = re.sub(r'<w:sectPr>.*?</w:sectPr>', '', x, flags=re.S)
        x = x.replace('</w:body>', sect + '</w:body>')
        data = x.encode('utf8')
    zout.writestr(item, data)
zout.close()
print('wrote', sys.argv[1])
