from fetch import RAW,get
import re,time,zipfile,sys
def bulk():
    files=re.findall(r"'(\d{4}_\dQ_(?:BS|PL)_\d+.zip)'",(RAW/'dart/items.html').read_text('utf8'))
    for i,file in enumerate(files):
        if not (RAW/'dart'/file).exists():
            try:
                data=get('dart/'+file,'https://opendart.fss.or.kr/cmm/downloadFnlttZip.do?fl_nm='+file)
                print(i,file,len(data))
                time.sleep(.45)
            except RuntimeError as e:print(e)
if __name__=='__main__':
    if 'bulk' in sys.argv:bulk()
    if 'check' in sys.argv:
        for f in sorted((RAW/'dart').glob('2026_3*.zip')):
            z=zipfile.ZipFile(f)
            for i in z.namelist():
                print(i.encode('cp437').decode('cp949'),z.open(i).read(420).decode('cp949','replace')[:255])
