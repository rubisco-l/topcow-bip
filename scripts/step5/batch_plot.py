"""逐例分布与交通动脉候选筛选表现。"""
from matplotlib.figure import Figure
from matplotlib import rcParams,font_manager
import numpy as np
from .batch_cluster import OUT
from .batch_summary import read

def main():
    for name in ['Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC','SimHei']:
        if name in font_manager.get_font_names():
            rcParams['font.sans-serif']=[name,'DejaVu Sans']
            break
    rcParams['axes.unicode_minus']=False
    s=read(OUT/'summary.csv')
    cases=read(OUT/'cases.csv')
    bg,muted,ink,blue,gold='#0a192a','#acc4d5','#edf4fe','#47d6c6','#ffba66'
    fig=Figure(figsize=(15,8),facecolor=bg)
    def text(x,y,t,size=13,c=ink):
        fig.text(x,y,t,va='center',fontsize=size,color=c)
    text(.05,.922,'105 例 MRA   /   K-means 能稳定分出交通动脉吗？',23)
    text(.05,.854,'Step 4 优化后  ·  3,220 段参与聚类  ·  3,049 段可评价  ·  175 段以交通动脉为主',14,muted)
    text(.05,.756,'01    三分类与参考类别的一致性（ARI）',15)
    text(.528,.756,'02    交通动脉候选筛选（按段汇总）',15)
    labels=['A   几何','B   加位置','C   加方向','D   加拓扑','E   加截面']
    for idx in range(2):
        ax=fig.add_axes([.136+idx*.43,.255,.34 if not idx else .38,.433],facecolor='#11273b')
        ax.set(yticks=range(5),yticklabels=labels if not idx else list('ABCDE'),ylim=(4.55,-.55))
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted,length=0,pad=9,labelsize=12)
        ax.grid(axis='x',alpha=.17)
        if not idx:
            ax.axvline(0,color=muted,lw=1)
            for j,k in enumerate('ABCDE'):
                a=np.array([float(r['ARI']) for r in cases if r['group']==k])
                ax.scatter(a,j+np.random.default_rng(j).uniform(-.22,.22,len(a)),color=blue,alpha=.52,s=13)
                ax.scatter(a.mean(),j,marker='D',color=gold,s=54)
        else:
            ax.set_xlim(0,.85)
            for offset,key,color in [(-.19,'recall',blue),(.04,'precision',gold),(.26,'f1',ink)]:
                v=[float(r[key]) for r in s]
                ax.barh(np.arange(5)+offset,v,height=.15,color=color)
                for j,b in enumerate(v):
                    ax.text(b+.01,j+offset,f'{b:.1%}',va='center',color=color,fontsize=10)
    text(.05,.153,'青点为病例，黄色菱形为均值。ARI 越接近 1 一致性越高。',11,muted)
    text(.56,.153,'召回率',12,blue)
    text(.67,.153,'精确率',12,gold)
    text(.78,.153,'F1',12)
    text(.05,.084,'A 至 E 依次累加特征。每例独立聚为三簇，用其余 104 例的类别中心命名。只评价血管段候选，不判断病例级缺失。',11,muted)
    text(.05,.037,'TopCoW Challenge Organizers   ·   TopCoW Training Data and External Testsets   ·   doi.org/10.5281/zenodo.15692630',9,muted)
    fig.savefig(OUT/'overview.png',dpi=145)
if __name__=='__main__':
    main()
