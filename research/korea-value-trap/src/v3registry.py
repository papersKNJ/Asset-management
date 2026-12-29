from v3source import *
def registry():
    rows=[]
    for f in sorted((INPUT/'annual').glob('*.html')):
        doc=fromstring(f.read_text('utf8'))
        for r in doc.xpath('//tbody/tr'):
            a=r.xpath('./td')
            code=re.search(r"'(\w{5})'",a[2].xpath('.//a/@onclick')[0])
            no=re.search(r"'(\d{14})'",a[3].xpath('.//a/@onclick')[0])
            title=''.join(a[3].text_content().split())
            date,tm=a[1].text_content().strip().split()[:2]
            ym=re.search(r'\((\d{4})[.](\d{2})\)',title)
            rows.append([f.name[:4],int(a[0].text_content()),code[1]+'0' if code else '',a[2].text_content().strip(),no[1],date.replace('-',''),tm,title,ym[1]+ym[2] if ym else '',bool('정정' in title),bool('연결포함' in title)])
    df=pd.DataFrame(rows,columns='y idx id name kind date tm title ym revised cfs'.split())
    q=df.groupby('y').agg(n=('kind','size'),maximum=('idx','max'),unique=('kind','nunique'))
    print(q)
    put(q.reset_index(),'batches')
    # Only completely enumerated years with no repeated filing.
    valid=q.index[(q.n==q.maximum)&(q.n==q.unique)]
    df=df[df.y.isin(valid)].sort_values(['date','tm','kind']).copy()
    put(df,'kind')
    print('no id',sum(df.id==''),'no period',sum(df.ym==''),'revisions',df.revised.sum())
    return df
def candidates(df):
    a=read(PRO/'filings.csv')
    a['ym']=(a.year*100+a.q*3).astype(str)
    a=a[a.ok_date&a.book.notna()&a.op.notna()&a.assets.gt(0)&a.common_n.gt(0)&a.common_n.eq(a.total_n)].sort_values('fs_div').drop_duplicates(['id','ym'])
    b=df[~df.revised].drop_duplicates(['id','ym'],keep=False)
    x=b.merge(a[['id','ym','rcept_no','fs_div','book','op','assets','corp_code']],on=['id','ym'])
    x['delay']=(pd.to_datetime(x.rcept_no.str[:8])-pd.to_datetime(x.date)).dt.days
    x=x[x.delay>20].copy()
    x=x[x.ym.str[4:].isin(['03','06','09','12'])&x.ym.ge('201603')]
    x=x[x.date<'20261101']
    x=x.sort_values(['delay','kind'],ascending=[False,True])
    put(x,'candidates')
    print(x.groupby('y').size().to_dict())
    return x
if __name__=='__main__':candidates(registry())
