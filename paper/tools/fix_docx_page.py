"""Force A4 paper and 2.2 cm margins in a pandoc-generated docx (pandoc leaves
the page size to the application default, which LibreOffice takes as Letter)."""
import re, shutil, sys, zipfile, os
path = sys.argv[1]
tmp = path + '.tmp'
page = ('<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1247" w:right="1247" w:bottom="1247" w:left="1247" w:header="708" w:footer="708" w:gutter="0"/>')
with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == 'word/document.xml':
            x = data.decode('utf8')
            x = re.sub(r'<w:pgSz[^>]*/>|<w:pgMar[^>]*/>', '', x)
            if re.search(r'<w:sectPr\s*/>', x):
                x = re.sub(r'<w:sectPr\s*/>', '<w:sectPr>' + page + '</w:sectPr>', x, count=1)
            elif '<w:sectPr' in x:
                x = re.sub(r'(<w:sectPr[^>]*>)', r'\1' + page, x, count=1)
            else:
                x = x.replace('</w:body>', '<w:sectPr>' + page + '</w:sectPr></w:body>')
            data = x.encode('utf8')
        zout.writestr(item, data)
shutil.move(tmp, path)
print('page size fixed in', path)
