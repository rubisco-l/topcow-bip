"""读取特征筛选结果，显示外折入选频率与性能。"""
from collections import Counter
import numpy as np
from matplotlib import rcParams,font_manager
from matplotlib.figure import Figure
from .feature_selection import OUT,KEYS,METHODS,f,s

def main():
    rcParams['font.sans-serif']=[n for n in ['Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC'] if n in font_manager.get_font_names()]+['DejaVu Sans']
    data=f.read(OUT/'summary.csv')
    log=f.read(OUT/'features.csv')
    assert len(data)==126 and len(log)==275
    groups=['Pearson','L1','MI','Fisher','Forward','Layer1','Layer2','Layer3']
    counts={}
    for g in groups:
        rows=[r for r in log if r['method']+(r['layer'] if r['method']=='Layer' else '')==g]
        assert len(rows)==25
        counts[g]=Counter(k for r in rows for k in r['features'].split())
    f.write_csv(OUT/'frequency.csv',[dict(feature=k,**{g:counts[g][k]/25 for g in groups}) for k in KEYS])
    labels=['原始 15 维','全部 28 维','Pearson 去冗余','L1 逻辑回归','分层 Fisher','互信息','Fisher','PCA','前向选择']
    page=Figure(figsize=(15,7.6),facecolor='white')
    grid=page.add_gridspec(1,2,width_ratios=[8,3],left=.1,right=.97,bottom=.18,top=.78,wspace=.12)
    page.text(.025,.92,'特征选择对七类血管识别的影响',fontsize=22,color='#12334c')
    page.text(.025,.855,'105 例 MRA   /   患者级五折交叉验证，重复 5 次   /   固定分层 FCM 与拓扑规则   /   数值为五次均值',fontsize=12)
    for panel,(task,col,names,title) in enumerate([('seven','f1',s.NAMES+['Macro'],'七分类  ·  F1'),('patient','balanced',f.NAMES,'存在性  ·  平衡准确率')]):
        ax=page.add_subplot(grid[0,panel])
        vals=np.array([[float(r[col]) for r in data if r['method']==m and r['task']==task] for m in METHODS])
        ax.imshow(vals,aspect='auto',vmin=.12 if not panel else .45,vmax=.86,cmap='Blues')
        ax.set_xticks(range(len(names)),names)
        ax.set_yticks(range(9),labels if not panel else ['']*9)
        ax.set_title(title,pad=12,fontsize=14)
        for (i,j),v in np.ndenumerate(vals):
            ax.text(j,i,f'{v:.3f}' if not panel else f'{v:.1%}',ha='center',va='center',fontsize=11,
                    color='white' if v>(.54 if not panel else .68) else '#143754',
                    bbox=dict(facecolor='none',edgecolor='#ffac33',linewidth=2,pad=4) if v==vals[:,j].max() else None)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.tick_params(length=0,pad=8)
    page.text(.025,.055,'橙框为列内最高均值。七分类合并左右 Pcom，病例判断按侧别单独评价。各方法仅改变聚类输入，解剖规则仍可直接使用原始特征。',fontsize=11)
    page.savefig(OUT/'comparison.png',dpi=165)

if __name__=='__main__':main()
