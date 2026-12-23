"""B 组 028 三维复核和五次重复的混淆诊断。python -m scripts.step5.wide_review"""
from collections import Counter
import numpy as np
from matplotlib import rcParams,font_manager
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from matplotlib.collections import PolyCollection
from sklearn.metrics import confusion_matrix
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from ..step4 import ROOT,nib,reference,marching_cubes,vessel_graph
from .cluster import match,write_csv
from .batch_summary import read
from .step5_features import NAMES as CODES

BASE=ROOT/'results/step5'
SRC=BASE/'expand105'
OUT=SRC/'review'
LABELS=['ICA','BA','ACA','MCA','PCA','Acom','Pcom']
SEEDS=['42','7','19','73','101']
COL=dict(zip(LABELS+['excluded'],['#60bbff','#bd91ff','#57d8a0','#ff9853','#ff83bb','#ffe043','#00e4ef','#778699']))
BG='#0a1a2c'
FG='#f2f7ff'
MUTE='#afc4d7'
rcParams['font.sans-serif']=[k for k in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC') if k in font_manager.get_font_names()]+['DejaVu Sans']
features={(r['case'],r['edge_id']):r for r in read(BASE/'optimized105/edges.csv')}
data=read(SRC/'edges.csv')
def key(r):return r['case'],r['edge']
def feat(r):return features[key(r)]
def high(r):return float(feat(r)['coverage'])>=.5

def analyze():
    rows=[r for r in data if r['reference'] in LABELS]
    metrics=read(SRC/'metrics.csv')
    assert len(set((r['seed'],*key(r)) for r in data))==len(data)==16100
    matrices=[]
    for seed in SEEDS:
        subset=[r for r in rows if r['seed']==seed]
        assert len(subset)==3031 and len(set(r['case'] for r in subset))==105
        for name in LABELS:
            old,=[r for r in metrics if r['method']=='Wide' and r['seed']==seed and r['task']=='seven' and r['label']==name]
            assert sum(r['reference']==r['Wide']==name for r in subset)==int(old['tp'])
    for group,rs in [('all',rows),('coverage_ge_50',[r for r in rows if high(r)]),('coverage_lt_50',[r for r in rows if not high(r)])]:
        cm=confusion_matrix([r['reference'] for r in rs],[r['Wide'] for r in rs],labels=LABELS)
        rates=cm/np.maximum(1,cm.sum(1,keepdims=True))
        print(group,len(rs)//5,cm.trace(),len(rs),np.round(rates.diagonal(),3))
        for a,name in enumerate(LABELS):
            for b,pred in enumerate(LABELS):
                g=[r for r in rs if r['reference']==name and r['Wide']==pred]
                matrices.append(dict(group=group,reference=name,pred=pred,total=int(cm[a,b]),per_repeat=cm[a,b]/5,
                    fraction=rates[a,b],cases=len({r['case'] for r in g}),
                    **{k:np.median([float(feat(r)[k]) for r in g]) if g else '' for k in ['coverage','purity','length_mm','lateral','diameter_mm']}))
        if group=='all':
            fig=Figure(figsize=(12,8.5),facecolor='white')
            fig.text(.06,.925,'B 组   /   七类血管段混淆矩阵',fontsize=20,color='#122f50')
            fig.text(.06,.868,'105 例 MRA    ·    每次 3031 段    ·    五次折外预测汇总    ·    行为参考，列为预测',fontsize=12)
            ax=fig.add_axes([.18,.15,.77,.65])
            ax.imshow(rates,cmap='Blues',aspect='auto',vmin=0,vmax=1)
            ax.set_xticks(range(7),LABELS)
            ax.set_yticks(range(7),[f'{n}   ({v//5})' for n,v in zip(LABELS,cm.sum(1))])
            ax.tick_params(length=0,pad=10,labelsize=12)
            for (i,j),pct in np.ndenumerate(rates):
                ax.text(j,i,f'{pct:.1%}' if cm[i,j] else '–',ha='center',va='center',fontsize=13,
                    color='white' if i==j else '#9e360c' if pct>=.1 else '#23486a',
                    bbox=dict(fc='#ffe6c6',ec='none',pad=5) if i!=j and pct>=.1 else None)
            for sp in ax.spines.values():sp.set_visible(False)
            fig.text(.06,.045,'括号为每次评价的骨架段数。橙色表示该类至少 10% 被判成另一类。“–” 表示无记录。',fontsize=11)
            fig.savefig(OUT/'confusion.png',dpi=165)
    write_csv(OUT/'confusion.csv',matrices)
    errors=[]
    for r in rows:
        if r['reference']!=r['Wide']:
            errors.append({**{a:r[a] for a in ['case','seed','fold','edge','reference','Wide']},
                **{a:feat(r)[a] for a in ['composition','length_mm','coverage','purity']}})
    write_csv(OUT/'errors.csv',errors)
    tally=Counter(key(r) for r in errors)
    print('errors',len(errors),'all five',sum(n==5 for n in tally.values()))

def visualize():
    rows=[r for r in data if r['case']=='028' and r['seed']=='42']
    image=nib.load(ROOT/'results/step4/028/after/mask.nii.gz')
    mask=np.asarray(image.dataobj)>0
    gt=reference('028',mask.shape,image.affine,ROOT/'annotations/TopCoW2024')
    graph=vessel_graph(mask,image.affine)
    labels=match(graph,gt)
    edges=[e for _,_,e in graph.edges(data=True)]
    assert len(rows)==len(edges)==38
    summary=[]
    for i,(r,e,l) in enumerate(zip(rows,edges,labels)):
        assert i==int(r['edge'])==e['id'] and l['composition']==feat(r)['composition']
        votes=[a['Wide'] for a in data if key(a)==key(r)]
        summary.append(dict(edge=i,reference=r['reference'],seed42=r['Wide'],composition=l['composition'],
            length_mm=e['length_mm'],votes=str(dict(Counter(votes))),correct=sum(v==r['reference'] for v in votes) if r['reference']!='excluded' else ''))
    write_csv(OUT/'028_edges.csv',summary)
    wrong=[i for i,r in enumerate(rows) if r['reference'] not in ('excluded',r['Wide'])]
    print('028',wrong)
    assert wrong==[0,7,13,15,19]
    def surface(m):
        v,t,_,_=marching_cubes(np.pad(m.astype('f'),1),.5)
        return nib.affines.apply_affine(image.affine,v-1),t
    v,t=surface(mask)
    center=(v.min(0)+v.max(0))/2
    # 将同一个 Step 4 表面三角面按最近骨架点分配，仅供显示，不参与评分。
    cloud=np.vstack([e['mm'] for e in edges])
    owner=np.repeat(np.arange(len(edges)),[len(e['mm']) for e in edges])
    edge_id=owner[cKDTree(cloud).query(v[t].mean(1))[1]]
    meshes=[[],[],[]]
    for code in np.unique(gt[gt>0]):
        name=CODES[int(code)].split('-')[-1]
        meshes[0].append((*surface(gt==code),name if name in COL else 'excluded',CODES[int(code)]))
    for i,r in enumerate(rows):
        tri=t[edge_id==i]
        if not len(tri):continue
        ix,inv=np.unique(tri,return_inverse=True)
        tip=f"E{i} · {r['reference']} → {r['Wide']}<br>{labels[i]['composition']}<br>{edges[i]['length_mm']:.2f} mm"
        for j,k in [(1,'reference'),(2,'Wide')]:
            meshes[j].append((v[ix],inv.reshape(-1,3),r[k],tip))
    titles=['官方多类别标注','Step 4 骨架段参考类别','B 组七分类预测']
    fig=make_subplots(rows=1,cols=3,specs=[[dict(type='scene')]*3],subplot_titles=titles,horizontal_spacing=.015)
    page=Figure(figsize=(16,7.4),facecolor=BG)
    page.text(.025,.917,'028   /   Willis 环七分类复核',fontsize=23,color=FG)
    page.text(.975,.92,'MRA    ·    B 组    ·    seed 42    ·    第 3 折',ha='right',fontsize=13,color=MUTE)
    legend=''.join(f'<span style="color:{c}">● {k if k!="excluded" else "未评分"}</span>　' for k,c in COL.items())
    for a,(k,c) in enumerate(COL.items()):
        page.text(.028+a*.12,.837,'● '+('未评分' if k=='excluded' else k),color=c,fontsize=13)
    def project(x):
        a,b,c=(x-center).T
        return np.column_stack((a,.94*b+.342*c,-.342*b+.94*c))
    # 平滑光照法向量，不改变分割表面或评分。
    def gradients(m):
        field=gaussian_filter(np.pad(m.astype('f'),2),1.3)
        return np.array(np.gradient(field))
    grad=gradients(mask)
    inv=np.linalg.inv(image.affine)
    for j,group in enumerate(meshes):
        ax=page.add_axes([.009+j*.33,.17,.322,.56])
        ax.set_title(titles[j],fontsize=14,color=FG,pad=5)
        triangles,colors=[],[]
        for points,tris,name,tip in group:
            fig.add_trace(go.Mesh3d(**dict(zip('xyz',points.T)),**dict(zip('ijk',tris.T)),
                      color=COL[name],hovertemplate=tip+'<extra></extra>',showlegend=False),row=1,col=j+1)
            p=project(points)[tris]
            field=grad if j else gradients(gt==next(k for k,n in CODES.items() if n==tip))
            coords=nib.affines.apply_affine(inv,points[tris].mean(1)).T+2
            norm=np.column_stack([map_coordinates(m,coords,order=1) for m in field])@inv[:3,:3]
            normal=project(center-norm)
            normal/=np.linalg.norm(normal,axis=1)[:,None].clip(1e-9)
            light=.42+.58*np.maximum(0,normal@np.array([-.31,.36,.88]))
            triangles.append(p)
            colors.append(np.array(to_rgb(COL[name]))*light[:,None].clip(0,1))
        tri=np.concatenate(triangles)
        order=np.argsort(tri[:,:,2].mean(1))
        ax.add_collection(PolyCollection(tri[order,:,:2],facecolors=np.vstack(colors)[order],edgecolors='none',antialiased=False))
        ax.set(xlim=(-27,27),ylim=(-22,22),aspect='equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis('off')
        if j>0:
            for i in wrong:
                p=edges[i]['mm']
                off={0:(20,-27),7:(39,2),13:(35,-27),15:(18,29),19:(-38,-23)}[i]
                xy=project(p[[len(p)//2]])[0,:2]
                ax.annotate(f'E{i}',xy,xytext=off,textcoords='offset points',color=FG,fontsize=10,
                    ha='center',bbox=dict(fc=BG,ec='#cfdfec',boxstyle='round,pad=.22'),
                    arrowprops=dict(arrowstyle='-',color=FG,lw=.9))
    page.text(.025,.107,'误判段     E0   ICA → MCA           E7   右 Pcom → PCA           E13、E19   PCA → BA           E15   Acom → ACA',color=FG,fontsize=14)
    page.text(.025,.042,'中、右图将段标签投影至同一 Step 4 表面。34 段可评分，29 段正确。4 段无参考类别。   TopCoW 2024    ·    DOI 10.5281/zenodo.15692630',color=MUTE,fontsize=11)
    page.savefig(OUT/'028.png',dpi=170)
    for j in [2,3]:
        for i in wrong:
            p=edges[i]['mm']
            fig.add_trace(go.Scatter3d(**dict(zip('xyz',p[[len(p)//2]].T)),mode='text',text=[f'E{i}'],
                textfont=dict(color='white',size=13),hoverinfo='skip',visible=False,showlegend=False),row=1,col=j)
    fig.update_layout(paper_bgcolor=BG,font_color=FG,margin=dict(l=0,r=0,b=0,t=48))
    fig.update_scenes(bgcolor=BG,aspectmode='cube',camera=dict(eye=dict(x=0,y=-.56,z=1.54),
        up=dict(x=0,y=.94,z=.342),projection=dict(type='orthographic')),
        **{k+'axis':dict(range=[a-26,a+26],visible=False) for k,a in zip('xyz',center)})
    html=fig.to_html(full_html=False,include_plotlyjs=True,default_height='58vh',config=dict(displaylogo=False,scrollZoom=True),
         post_script="""const el=document.getElementById('{plot_id}');let busy=false;
         el.on('plotly_relayout',ev=>{if(busy)return;const k=Object.keys(ev).find(s=>/^scene[23]?[.]camera$/.test(s));
         if(!k)return;busy=true;let p={};for(let s of ['scene','scene2','scene3'])if(s+'.camera'!==k)p[s+'.camera']=ev[k];
         Plotly.relayout(el,p).finally(()=>busy=false)});
         window.focusEdge=function(i){let a=[],b=[];el.data.forEach((d,n)=>{if(d.type=='mesh3d'){
         a.push(n);b.push(i<0||d.scene=='scene'||d.hovertemplate.startsWith('E'+i+' ')?1:.1)}});
         Plotly.restyle(el,{opacity:b},a)};""")
    buttons=''.join(f"""<button onclick="focusEdge({i})">E{i}　{rows[i]['reference']} → {rows[i]['Wide']}</button>""" for i in wrong)
    (OUT/'028.html').write_text(f"""<!doctype html><meta charset="utf-8"><title>028 · B 组七分类</title>
    <style>body{{background:{BG};color:{FG};font:16px/1.7 sans-serif;margin:2%}}button{{background:#173956;color:white;border:1px solid #6989a6;padding:9px;margin:4px;cursor:pointer;border-radius:6px}}</style>
    <h2>028　/　七分类复核　·　seed 42　第 3 折　·　29 / 34 正确</h2>{legend}
    {html}<button onclick="focusEdge(-1)">显示全部</button>{buttons}
    <p>点选误判段淡化其余区域。拖动旋转，滚轮缩放，松开后同步视角。悬停查看段号、标注组成和长度。</p>
    <p>中、右图按最近中心线点把段类别映射至 Step 4 表面，仅用于展示。未评分段在中图为灰色。左图为官方标注原始几何，左右同类使用相同颜色。</p>
    TopCoW 2024 · DOI 10.5281/zenodo.15692630""",encoding='utf8')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    analyze()
    visualize()
