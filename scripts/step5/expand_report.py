"""汇总分层调参结果和外折选择次数。"""
from collections import Counter
from matplotlib import font_manager,rcParams
from matplotlib.figure import Figure
import numpy as np
from .expand_layers import f,s,OUT,METHODS

def main():
    rows=f.read(OUT/'summary.csv')
    log=f.read(OUT/'parameters.csv')
    metrics=f.read(OUT/'metrics.csv')
    previous=OUT.parent/'tune105'
    edges=f.read(OUT/'edges.csv')
    patients=f.read(OUT/'patients.csv')
    assert len(edges)==16100 and len(patients)==6300
    assert [(r['seed'],r['case'],r['fold'],r['edge'],r['Base']) for r in edges]==[
        (r['seed'],r['case'],r['fold'],r['edge'],r['Both']) for r in f.read(previous/'edges.csv')]
    def cases(source,key):
        return {(r['seed'],r['case'],r['label']):r['call'] for r in source if r['method']==key}
    assert cases(patients,'Base')==cases(f.read(previous/'patients.csv'),'Both')
    for m in METHODS:
        assert len(cases(patients,m))==1575
    freq,paired=[],[]
    for method in METHODS:
        group=[r for r in log if r['method']==method]
        assert len(group)==25
        for j in range(1,5):
            for var in ['d','k']:
                counts=Counter(int(r[var+str(j)]) for r in group)
                for value,n in counts.most_common():
                    freq.append(dict(method=method,layer=j,parameter=var,value=value,count=n))
        for seed in s.SEEDS:
            x=[float(r['f1']) for r in metrics if r['task']=='seven' and r['seed']==str(seed) and r['method']==method]
            assert len(x)==7
            paired.append(dict(method=method,seed=seed,macro=np.mean(x)))
    f.write_csv(OUT/'frequency.csv',freq)
    f.write_csv(OUT/'repeats.csv',paired)
    rcParams['font.sans-serif']=[k for k in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC') if k in font_manager.get_font_names()]+['DejaVu Sans']
    page=Figure(figsize=(14,7.4),facecolor='white')
    page.text(.05,.91,'105 例 MRA   /   扩大簇数与交通动脉独立分支',fontsize=21,color='#103757')
    page.text(.05,.846,'按患者外层五折、内层三折，重复 5 次。每列橙框标出最高均值。',fontsize=12)
    for i,(task,field,labels,title,rect) in enumerate([
        ('seven','f1',s.NAMES+['Macro'],'七分类 F1',[.135,.52,.82,.24]),
        ('screen','f1',f.NAMES,'交通动脉专项筛选 F1',[.135,.125,.34,.24]),
        ('patient','balanced',f.NAMES,'病例平衡准确率',[.615,.125,.34,.24])]):
        vals=np.array([[float(r[field]) for r in rows if r['task']==task and r['method']==m] for m in METHODS])
        ax=page.add_axes(rect)
        ax.imshow(vals,vmin=.3,vmax=.9,aspect='auto',cmap='Blues')
        ax.set_xticks(range(len(labels)),labels)
        ax.set_yticks(range(4),['上轮联合优化','簇上限 42','仅拆分支','扩簇与拆分'])
        ax.tick_params(length=0,pad=8,labelsize=11)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.set_title(title,loc='left',pad=10,fontsize=13)
        for (a,b),v in np.ndenumerate(vals):
            ax.text(b,a,f'{v:.1%}' if i==2 else f'{v:.3f}',color='white' if v>.62 else '#133653',
                    va='center',ha='center',fontsize=11,
                    bbox=dict(facecolor='none',edgecolor='#ffab25',linewidth=1.8,pad=3) if v==vals[:,b].max() else None)
    page.text(.05,.024,'七分类对 3031 段做互斥预测。专项筛选沿用 3049 段与独立阈值。病例级参考为官方存在性标注。',fontsize=10)
    page.savefig(OUT/'comparison.png',dpi=165)

if __name__=='__main__':main()
