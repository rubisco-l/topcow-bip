"""汇总五次划分；分型识别与旧版合并筛选分开比较。"""
import numpy as np
from matplotlib import rcParams,font_manager
from matplotlib.figure import Figure
from .fuzzy import OUT,NAMES,METHODS,read,write_csv,stats

def main():
    rows=read(OUT/'metrics.csv')
    assert len(rows)==145
    pts=read(OUT/'patients.csv')
    assert len(pts)==len(set((r['case'],r['artery']) for r in pts))==315
    summary=[]
    for row in rows[:29]:
        key={k:row[k] for k in ['level','method','artery']}
        group=[r for r in rows if all(r[k]==v for k,v in key.items())]
        assert len(set(r['seed'] for r in group))==5
        if row['level']=='patient':
            sub=[r for r in pts if r['artery']==row['artery']]
            m=stats(*[np.array([bool(int(r[k])) for r in sub]) for k in ('official',row['method'])])
            assert all(int(row[k])==m[k] for k in ['tp','fp','fn','tn'])
        for metric in ['precision','recall','specificity','f1','balanced']:
            a=np.array([float(r[metric]) for r in group])
            key[metric]=a.mean()
            key[metric+'_sd']=a.std()
        summary.append(key)
    write_csv(OUT/'summary.csv',summary)
    for font in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC'):
        if font in font_manager.get_font_names():
            rcParams['font.sans-serif']=[font,'DejaVu Sans']
            break
    bg='#091c2c'
    ink='#edf6fc'
    mute='#b2cadd'
    page=Figure(figsize=(14,7.8),facecolor=bg)
    def text(x,y,s,size=12,color=ink):
        page.text(x,y,s,fontsize=size,va='center',color=color)
    text(.044,.925,'105 例 MRA   /   交通动脉分型识别',22)
    text(.044,.855,'患者级五折交叉验证，重复 5 次    ·    数值为均值 ± 划分间标准差    ·    分数越高越好',13,mute)
    for i,(level,metric,title,col) in enumerate([('edge','f1','血管段筛选   /   F1','#49dece'),('patient','balanced','病例存在性   /   平衡准确率','#ffc778')]):
        x=.163+i*.415
        text(x,.735,title,16,col)
        for k,n in enumerate(NAMES):
            text(x+.019+.124*k,.638,n)
            cells=[next(r for r in summary if r['method']==m and r['level']==level and r['artery']==n) for m in METHODS]
            for j,r in enumerate(cells):
                y=.553-j*.095
                best=r[metric]==max(v[metric] for v in cells)
                text(x+.124*k,y,f"{r[metric]:.3f} ± {r[metric+'_sd']:.2f}",12,col if best else ink)
    for j,t in enumerate(['分型 K-means','FCM','解剖模糊规则','FCM + 规则']):
        text(.04,.553-j*.095,t,12,mute)
    text(.044,.139,'彩色为各列最高均值。段级参考来自中心线投票，病例级参考来自官方 YML；两项任务分别选择阈值。',12,mute)
    text(.044,.066,'TopCoW Challenge Organizers   ·   TopCoW Training Data and External Testsets   ·   doi.org/10.5281/zenodo.15692630',10,mute)
    page.savefig(OUT/'comparison.png',dpi=145)
if __name__=='__main__':
    main()
