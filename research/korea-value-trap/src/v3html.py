from v3source import *
def clean(a):return re.sub(r'[\s\u3000\xa0]+','',a)
def num(t):
    s=t.replace(',','').replace('−','-').replace('(','-').replace(')','')
    return int(s) if re.fullmatch(r'-?\d+',s) else None
def parse(f):
    doc=fromstring(f.read_bytes())
    rows=[]
    for t in doc.xpath('//table'):
        prev=t.getprevious()
        if prev is None:continue
        title=clean(prev.text_content())
        typ='CFS' if title.startswith('연결') else 'OFS'
        if not re.match(r'^(연결)?(재무상태표|포괄손익계산서|손익계산서)',title):
            if '발행주식의총수' not in clean(t.text_content()) or '유통주식' not in clean(t.text_content()):continue
            cells=[[clean(x.text_content()) for x in r.xpath('./td|./th')] for r in t.xpath('.//tr')]
            if len(cells)<3 or not cells[1] or not cells[1][0].startswith('보통주') or '합계' not in cells[1]:continue
            for a in cells:
                if a and re.match('^(Ⅳ|IV|4)[.]?발행주식의총수',a[0]) and len(a)>1+cells[1].index('합계'):
                    for k,i in [('common',1),('total',1+cells[1].index('합계'))]:
                        rows.append(['shares',k,num(a[i]),a[0],title[:125]])
            continue
        if '단위:원' not in title:continue
        for r in t.xpath('.//tr'):
            a=[clean(x.text_content()) for x in r.xpath('./td')]
            if len(a)<2:continue
            nm=re.sub('^[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ.0-9]+','',a[0])
            k=None
            if nm=='자산총계':k='assets'
            if nm=='자본총계' and typ=='OFS' or typ=='CFS' and re.fullmatch('지배(기업|주주|회사|기업의소유주|기업소유주|기업의소유주지분)(의|에게|에|귀속되는|귀속|지분|소유주|소유지분|자본|합계|총계|순자산)+',nm) and '재무상태표' in title:k='book'
            if re.fullmatch('영업(이익|손실|손익)([(](손실|이익|손익)[)])?',nm):k='op'
            if k:
                idx=2 if k=='op' and len(a)==5 and '누적' in clean(t.text_content())[:145] else 1
                rows.append([typ,k,num(a[idx]),nm,title[:130]])
    return rows
def originals(reg):
    v=reg.set_index('kind')
    records=[]
    for f in sorted((INPUT/'viewer').glob('*.html')):
        if not f.stem.isdigit() or f.stem not in v.index:continue
        doc=fromstring(f.read_text('utf8'))
        opts=doc.xpath('//option[@selected and contains(@value,"|") and contains(text(),"보고서")]')
        if len(opts)!=1 or '정정' in opts[0].text_content():continue
        no=opts[0].get('value').split('|')[0]
        h=f.with_name(no+'.htm')
        if not h.exists():continue
        a=v.loc[f.stem]
        for typ,k,n,label,title in parse(h):
            records.append([a.id,a.ym,a.date,f.stem,no,typ,k,n,label,title])
    raw=pd.DataFrame(records,columns='id ym date kind key fs_div field amount label header'.split())
    put(raw,'extracted')
    idx=['id','ym','date','kind','key']
    raw=raw.dropna(subset=['amount']).drop_duplicates(idx+['fs_div','field'],keep=False)
    z=raw.pivot(index=idx+['fs_div'],columns='field',values='amount').reset_index()
    s=z[z.fs_div=='shares']
    z=z[z.fs_div!='shares'].drop(columns=['total','common']).merge(s[idx+['common','total']],on=idx,how='left')
    z=z.dropna(subset=['book','assets','op']).copy()
    z=z[z.assets>0]
    put(z,'first_values')
    print('extracted docs',raw.kind.nunique(),z.kind.nunique())
    return z
if __name__=='__main__':originals(read(OUT/'kind.csv',converters={'kind':str,'ym':str}))
