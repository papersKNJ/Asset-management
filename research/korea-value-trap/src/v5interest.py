from v5base import *
import v4rmw as old
def clean(s):return re.sub(r'\s+','',re.sub(r'<[^>]*>','',s)).replace('&nbsp;','')
def notes(z,m):
    head=re.search(r'<TITLE[^>]*>\s*3\.\s*연결재무제표\s*주석\s*</TITLE>',z)
    if not head:return
    end=re.search(r'<TITLE[^>]*>\s*4\.\s*재무제표\s*</TITLE>',z[head.end():])
    if not end:return
    z=z[head.end():head.end()+end.start()]
    for b in re.finditer(r'<TABLE\b[^>]*>.*?</TABLE>',z,re.S):
        if '이자비용' not in b[0]:continue
        prefix=clean(z[max(0,b.start()-550):b.start()])[-110:]
        first=clean(b[0])[:80]
        unit=re.findall(r'단위[:：]?(백만원|천원|원)',prefix+first)
        if not unit:continue
        rows=[]
        for tr in re.findall(r'<TR\b[^>]*>.*?</TR>',b[0],re.S):
            vals=[clean(t) for t in re.findall(r'<T(?:D|H|E|U)\b[^>]*>(.*?)</T(?:D|H|E|U)>',tr,re.S)]
            if vals:rows.append(vals)
        h=prefix+' '.join('|'.join(x) for x in rows[:3])
        if not re.search('금융비용|금융원가|금융손익',h+clean(b[0])[:250]):continue
        if not re.search('외환차손|이자수익|외화환산손실',clean(b[0])):continue
        for i,r in enumerate(rows):
            if '이자비용' not in r:continue
            a=r[r.index('이자비용')+1:]
            if not a or not all(re.fullmatch(r'[\d,]+',x) for x in a):continue
            header=prefix[-55:]+''.join(''.join(x) for x in rows[:min(i,3)])
            if not re.search('당기|당반기|당분기|당[13]분기',header):continue
            if re.search('전반기|전분기|전기',header) and not re.search('당기|당반기|당분기|당[13]분기',header.split('전')[0]) and len(a)<3:continue
            k=1 if re.search('3개월누적|3개월누계',header) else 0
            if m in (6,9) and not k and '누적' not in header:continue
            if len(a)<=k or len(a)>4:continue
            yield int(a[k].replace(',',''))*{'원':1,'천원':1000,'백만원':1000000}[unit[-1]],unit[-1],k,h,'|'.join(r)
def extra():
    base="data/raw/dartlab/dart/"
    cols="rcept_no,fs_div,reprt_code,sj_div,account_id,account_nm,currency,thstrm_amount,thstrm_add_amount"
    q=db.sql(f"""with raw as (
      select {cols} from read_parquet('{base}finance/*.parquet',union_by_name=true) where bsns_year<'2021'
      union all select {cols} from '{base}scan/finance.parquet' where bsns_year>='2021'),
    r as (select rcept_no,fs_div,account_id,
      try_cast(case when reprt_code='11011' then thstrm_amount
      when reprt_code='11013' then coalesce(thstrm_add_amount,thstrm_amount) else thstrm_add_amount end as bigint) amount
      from raw where currency='KRW' and sj_div in ('IS','CIS') and replace(account_nm,' ','')='이자비용'
      and account_id='-표준계정코드 미사용-')
    select rcept_no,fs_div,max(amount) as direct_amt from r where amount is not null
    group by all having count(distinct amount)=1 and max(amount)>=0""").df()
    a=tab('rmw_accounts',PRE).merge(q,on=['rcept_no','fs_div'],how='left',validate='m:1')
    rows=[]
    for f in sorted((INPUT/'hf/dart/docs').glob('*.parquet')):
        refs=a[(a.id==f.stem)&(a.fs_div=='CFS')].set_index('rcept_no').ym.to_dict()
        for no,z in db.sql(f"select rcept_no,string_agg(section_content,'' order by section_order) from '{f}' group by 1 order by 1").fetchall():
            if no not in refs:continue
            for t in notes(z,refs[no]%100):rows.append([f.stem,no,'CFS']+list(t))
    n=pd.DataFrame(rows,columns='id rcept_no fs_div note_amt unit column_no header data'.split())
    put(n,'note_audit')
    g=n.groupby(['id','rcept_no','fs_div']).note_amt.agg(['min','max']).reset_index()
    a=a.merge(g[g['min']==g['max']].drop(columns='max').rename(columns={'min':'note_amt'}),on=['id','rcept_no','fs_div'],how='left',validate='m:1')
    a['prior_interest']=a.interest
    inc=a.direct_amt.fillna(a.note_amt).where(a.direct_amt.isna()|a.note_amt.isna()|a.direct_amt.eq(a.note_amt))
    a['added']=a.interest.isna()&inc.notna()
    a.interest=a.interest.fillna(inc)
    a['reported']=a.pre-a.interest.where(a.interest.ge(0))
    a['cf_supplement']=a.pre-a.interest.fillna(a.cfint).where(a.interest.fillna(a.cfint).ge(0))
    a['woo_convention']=a.pre-a.interest.fillna(0).where(a.interest.fillna(0).ge(0))
    put(a,'rmw_accounts')
    print(a.groupby(a.ym%100)[['interest','prior_interest','direct_amt','note_amt','reported']].count())
    return a
if __name__=='__main__':
    old.accounts=extra
    old.put=put
    old.construct()
