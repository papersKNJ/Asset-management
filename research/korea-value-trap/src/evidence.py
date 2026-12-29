from fetch import get,ecos
for f,u in {
'delist':'https://kind.krx.co.kr/external/2017/02/17/000655/20170217001623/68051.htm',
'name':'https://kind.krx.co.kr/external/2023/05/15/002446/20230515005477/11013.htm',
'split':'https://www.samsung.com/global/ir/reports-disclosures/public-disclosure-view.71206/',
'normal':'https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20240312000736',
'fix':'https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20240523000216',
'normal_check':'https://kind.krx.co.kr/external/2025/02/18/000739/20250218001980/00591.htm',
'kind':'https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&marketType=stockMkt'
}.items():
    try:print(f,len(get('evidence/'+f+'.html',u)))
    except Exception as e:print(e)
for x,k in dict(cd='010502000',g3='010200000',g10='010210000',aa='010300000').items():
    for t,a,b in [(1,'20010101','20151231'),(2,'20160101','20261130')]:
        r=ecos('StatisticSearch',f'1/5000/817Y002/D/{a}/{b}/{k}',x+str(t))
        print(x,len(r),r[-1]['TIME'])
