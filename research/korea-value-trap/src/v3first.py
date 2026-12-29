from v3source import *
def report(no):
    url='https://kind.krx.co.kr/common/disclsviewer.do?method=search&acptno='+no
    file=INPUT/f'viewer/{no}.html'
    if not file.exists():time.sleep(.45)
    doc=fromstring(fetch(f'viewer/{no}.html',url).decode('utf8'))
    option=doc.xpath('//option[@selected and contains(@value,"|") and contains(text(),"보고서")]')
    if len(option)!=1 or '정정' in option[0].text_content():return
    key=option[0].get('value').split('|')[0]
    if not (INPUT/f'viewer/path_{key}.html').exists():time.sleep(.45)
    path=fetch(f'viewer/path_{key}.html','https://kind.krx.co.kr/common/disclsviewer.do?method=searchContents&docNo='+key).decode('utf8')
    link=re.search(r"setPath\('[^']+','(https://kind\.krx\.co\.kr/external/[^']+\.htm)'",path)
    if not link or key not in link[1] or no[8:] not in link[1]:return
    if not (INPUT/f'viewer/{key}.htm').exists():time.sleep(.45)
    b=fetch(f'viewer/{key}.htm',link[1])
    return key,len(b)
if __name__=='__main__':
    a=read(OUT/'candidates.csv',converters={'kind':str})
    failures=0
    # Rotate years. Prioritize corrections with the longest gap before the new version.
    a['rank']=a.groupby('y').cumcount()
    for i,no in enumerate(a.sort_values(['rank','y']).kind):
        if i>=int(sys.argv[1]):break
        try:
            found=report(no)
            print(no,found,flush=True)
            failures=0 if found else failures+1
        except Exception as e:
            print(str(e)[:100],flush=True)
            if getattr(e,'code',0) in (403,429):break
            failures+=1
        if failures>=3:break
