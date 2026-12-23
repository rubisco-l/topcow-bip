"""复核种子 42 的 Acom 错例。python -m scripts.step5.acom_review"""
import csv
import numpy as np
import nibabel as nib
from scipy import ndimage as nd
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ..step4 import ROOT, saved_cases, reference, vessel_graph, marching_cubes
from .cluster import match

BASE=ROOT/'results/step5'
OUT=BASE/'acom_review'
INFO={
 '023':('分段混合','E17 包含 15 个 Acom 点和 18 个 ACA 点，最高分 E16 为右 ACA。'),
 '028':('病例漏检','E15 的 6 个点均为 Acom。段级选中，病例级未过阈值。'),
 '155':('上游断裂','仅保留 70 / 413 个 Acom 体素，没有骨架段经过标注区。'),
 '026':('ACA 误报','真实标注无 Acom。E4 包含左 ACA 4 点、右 ACA 1 点。')}
BG='#091827'
FG='#edf5ff'
MUTE='#a4bed2'
GOLD='#ffbd4f'
RED='#ff7085'
GREEN='#42e3b4'
BLUE='#65c5ff'
HEAD=['真实标注','Step 4   骨架分段','Step 5   FCM + 规则']

def rows(name):
    with open(BASE/(name+'.csv'),encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def review(case,mask,aff,axes):
    aff=aff.astype('f').astype(float)
    gt=reference(case,mask.shape,aff,ROOT/'annotations/TopCoW2024')
    g=vessel_graph(mask,aff)
    edges=[d for _,_,d in g.edges(data=True)]
    labels=match(g,gt)
    def select(name):
        return [r for r in rows('fuzzy105/'+name) if r['case']==case and r['artery']=='Acom']
    patient,=select('patients')
    pred=select('edges')
    old=rows('batch105/cases/'+case)
    assert len(edges)==len(pred)==len(old)
    for i,(d,r,l,b) in enumerate(zip(edges,pred,labels,old)):
        assert d['id']==int(r['edge_id'])==int(b['edge_id'])==i
        assert l['composition']==b['composition']
    cut,=[r for r in rows('fuzzy105/thresholds') if r['method']=='Hybrid' and
          r['artery']=='Acom' and r['fold']==patient['fold']]
    score=np.array([float(r['Hybrid']) for r in pred])
    best=int(score.argmax())
    assert best=={'023':16,'028':15,'155':10,'026':4}[case]
    assert (score.max()>=float(cut['patient']))==bool(int(patient['Hybrid']))
    t=gt==10
    assert bool(t.any())==bool(int(patient['official']))
    world=lambda p:nib.affines.apply_affine(aff,p)
    center=world(np.argwhere(t).mean(0)) if t.any() else edges[best]['mm'].mean(0)
    # RAS 毫米坐标，从后下方观察，三列共用中心与比例。
    def project(x):
        a,b,c=(x-center).T
        return a,.8*b-.6*c,.6*b+.8*c
    fig=make_subplots(rows=1,cols=3,specs=[[dict(type='scene')]*3],
                      subplot_titles=HEAD,horizontal_spacing=.025)
    def add(obj,j):
        fig.add_trace(obj,row=1,col=j+1)
    def mesh(m,j,color,name,alpha):
        if not m.any():return
        v,f,_,_=marching_cubes(m.astype('f'),.5)
        x=world(v)
        add(go.Mesh3d(**dict(zip('xyz',x.T)),**dict(zip('ijk',f.T)),color=color,
                      opacity=alpha,name=name,hoverinfo='name',showlegend=False),j)
        # 静态图用表面采样点和深度着色，交互图使用完整三角网格。
        u,v,w=project(x)
        idx=np.argsort(w)
        from matplotlib.colors import to_rgb
        rgb=np.array(to_rgb(color))*np.clip(.86+.025*w,.45,1)[:,None]
        axes[j].scatter(u[idx],v[idx],s=32,c=rgb[idx],alpha=alpha,lw=0)
    mesh((gt>0)&(gt!=10)&(gt!=11)&(gt!=12),0,'#617d95','其他血管',.24)
    mesh(gt==11,0,BLUE,'R-ACA',1)
    mesh(gt==12,0,'#a796ff','L-ACA',1)
    mesh(t,0,GOLD,'Acom',1)
    mesh(mask,1,'#7796ac','优化后 Mask',.14)
    for j in (1,2):
        if t.any():
            add(go.Mesh3d(**mesh_data(t,world),name='真实 Acom 位置',color=GOLD,
                          opacity=.19,hoverinfo='name'),j)
            u,v,_=project(world(np.argwhere(t)))
            axes[j].scatter(u,v,s=28,color=GOLD,alpha=.07,lw=0)
        for i,d in enumerate(edges):
            focus=i==(17 if case=='023' else best)
            pick=int(pred[i]['pick_Hybrid'])
            color=([BLUE,'#bf99ff',GREEN,'#eb89ce','#75dce3'][i%5] if j==1 else '#64839d')
            if j==1 and focus:color=GOLD
            if j==2 and (pick or i==best):color=RED if pick else '#f5f7ff'
            bold=focus if j==1 else (pick or i==best)
            x=d['mm']
            tip=f"E{i} · {d['length_mm']:.2f} mm<br>{labels[i]['composition']}<br>融合分数 {score[i]:.5f}"
            add(go.Scatter3d(**dict(zip('xyz',x.T)),mode='lines',line=dict(color=color,width=11 if bold else 5),
                             hovertemplate=tip+'<extra></extra>',showlegend=False),j)
            u,v,_=project(x)
            axes[j].plot(u,v,color=color,lw=4 if bold else 1.8,zorder=6 if bold else 3,solid_capstyle='round')
            if bold:
                k=len(x)//2
                axes[j].annotate(f'E{i}',(u[k],v[k]),xytext=(10,13),textcoords='offset points',
                                 color=color,fontsize=10,zorder=8,bbox=dict(fc=BG,ec='none',pad=1))
            if j==1:
                axes[j].scatter(u[[0,-1]],v[[0,-1]],s=9,c=FG,zorder=5,lw=0)
                add(go.Scatter3d(**dict(zip('xyz',x[[0,-1]].T)),mode='markers',
                                 marker=dict(size=2,color=FG),hoverinfo='skip'),j)
    for ax in axes:
        ax.set(xlim=(-12,12),ylim=(-7,7),aspect='equal')
        ax.axis('off')
    kind,note=INFO[case]
    total=f'{mask[t].sum()} / {t.sum()} 体素保留' if t.any() else '标注无 Acom'
    status='判为存在' if int(patient['Hybrid']) else '判为缺失'
    line=f"E{best}   {score[best]:.3f}    段阈值 {float(cut['edge']):.3f}    病例阈值 {float(cut['patient']):.3f}"
    axes[0].text(0,1.02,f'{case}    {kind}    ·    {total}',transform=axes[0].transAxes,color=FG,fontsize=12)
    axes[0].text(0,-.08,note,transform=axes[0].transAxes,color=MUTE,fontsize=11)
    axes[2].text(0,1.02,status,transform=axes[2].transAxes,color=RED,fontsize=12)
    axes[2].text(0,-.08,line,transform=axes[2].transAxes,color=FG,fontsize=10)
    fig.update_layout(showlegend=False,paper_bgcolor=BG,font_color=FG,margin=dict(l=5,r=5,t=50,b=5))
    fig.update_scenes(aspectmode='cube',bgcolor=BG,camera=dict(eye=dict(x=0,y=-1.05,z=-1.4),
                      up=dict(x=0,y=.8,z=-.6),projection=dict(type='orthographic')),
                      **{s+'axis':dict(range=[c-12,c+12],visible=False) for s,c in zip('xyz',center)})
    html=fig.to_html(full_html=False,include_plotlyjs=True,default_height='65vh',config=dict(displaylogo=False,scrollZoom=True),
        post_script="""const el=document.getElementById('{plot_id}');let busy=false;
        el.on('plotly_relayout',ev=>{if(busy)return;
        const k=Object.keys(ev).find(s=>/^scene[23]?[.]camera$/.test(s));if(!k)return;
        busy=true;const patch={};for(const s of ['scene','scene2','scene3'])
        if(s+'.camera'!==k)patch[s+'.camera']=ev[k];
        Plotly.relayout(el,patch).finally(()=>busy=false);});""")
    (OUT/f'{case}.html').write_text(f"""<!doctype html><meta charset="utf-8"><title>Acom · {case}</title>
    <style>body{{background:{BG};color:{FG};font:16px/1.6 sans-serif;margin:2%}}p{{color:{MUTE}}}</style>
    <h2>{case}　{kind}　·　{total}　/　{status}</h2>{note}　{line}
    {html}<p>拖动旋转，滚轮缩放，松开后同步视角。悬停查看段号、标注组成与分数。坐标单位为 mm。</p>
    左图金色为 Acom，蓝色为右 ACA，紫色为左 ACA。中图金线为复核段，白点为段端点，其余颜色区分骨架段。
    右图红线为段级入选，若无入选则白线标示最高分段。后两列淡金色为真实 Acom 位置，仅供复核。
    <p>TopCoW 2024 · MRA · seed 42 · fold {patient['fold']} · DOI 10.5281/zenodo.15692630</p>""",encoding='utf8')

def mesh_data(t,world):
    v,f,_,_=marching_cubes(t.astype('f'),.5)
    return dict(zip('xyz',world(v).T))|dict(zip('ijk',f.T))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    rcParams['font.sans-serif']=[s for s in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC') if s in font_manager.get_font_names()]+['DejaVu Sans']
    page=Figure(figsize=(15,15),facecolor=BG)
    grid=page.subplots(4,3)
    page.subplots_adjust(left=.035,right=.965,bottom=.062,top=.883,hspace=.4,wspace=.08)
    page.text(.035,.95,'Acom   /   四例错误复核',color=FG,fontsize=25)
    page.text(.965,.95,'MRA    •    24 × 14 mm    •    seed 42',ha='right',color=MUTE,fontsize=13)
    for j,title in enumerate(HEAD):
        page.text(.035+.318*j,.92,title,color=GREEN,fontsize=15)
    for axes,(case,_,mask,aff) in zip(grid,saved_cases(ROOT.parent/'Step4个人任务',list(INFO))):
        review(case,mask,aff,axes)
    page.text(.035,.018,'金色为真实 Acom，中列金线为复核段。右列红线为段级入选，白线为未入选的最高分段。     TopCoW 2024  ·  DOI 10.5281/zenodo.15692630',color=MUTE,fontsize=11)
    page.savefig(OUT/'overview.png',dpi=170)
