"""在原生 MRA 的官方 ROI 内独立分段，真值只用于对照。"""
import colorsys
import numpy as np
import nibabel as nib
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .step5_branches import propagate, surfaces, compare, write_csv
from .step5_features import NAMES
from step4 import reconstruct
from .step5_plot import projection, PALETTE, BG, MUTED


def compare_roi(out, pred, affine, info, label):
    roi = tuple(slice(a,a+n) for a,n in zip(info['start'],info['size']))
    ref = np.asarray(nib.load(label).dataobj[roi])
    spacing = np.array(info['spacing_mm'])
    models, stats = [], []
    for name,mask in [('reference', ref>0), ('predicted', pred)]:
        folder = out/name
        folder.mkdir(exist_ok=True)
        graph = reconstruct(mask, affine, folder)
        sk = graph.graph['skeleton']
        nodes = np.zeros(mask.shape, dtype=int)
        ends = np.zeros_like(sk)
        chains = np.zeros_like(nodes)
        for k, node in graph.nodes(data=True):
            idx = tuple(node['vox'].T)
            if node['kind']=='junction':
                nodes[idx] = k+1
            elif node['kind']=='end':
                ends[idx] = True
        for _,_,edge in graph.edges(data=True):
            chains[tuple(edge['vox'].T)] = edge['id']+1
        chains[nodes>0] = 0
        region = propagate(np.pad(mask,1),spacing,np.pad(chains,1))[1:-1,1:-1,1:-1]
        assert np.array_equal(region>0,mask)
        border = np.ones_like(mask)
        border[1:-1,1:-1,1:-1] = False
        for key,vol in dict(endpoints=ends,junctions=nodes,
                            chains=chains,segments=region).items():
            dest = folder/(key+'.nii.gz')
            im = nib.Nifti1Image(vol.astype(np.uint16),affine)
            im.header.set_xyzt_units('mm')
            nib.save(im,dest)
        rows = compare(ref,chains,region,nodes,ends,affine,folder)
        stats.append(dict(source=name,voxels=mask.sum(),skeleton=sk.sum(),ends=ends.sum(),
                          border_ends=(ends & border).sum(),junctions=nodes.max(),branches=len(rows)))
        def points(sel):
            return nib.affines.apply_affine(affine,np.argwhere(sel))
        models.append((surfaces(region,affine),points(sk),points(nodes>0),points(ends & ~border),
                       points(ends & border),rows))
    write_csv(out/'topology.csv',stats)
    # 二值预测仅能给出真实各类别的覆盖率，不能解释为分类正确率。
    coverage = []
    for label_id in np.unique(ref[ref>0]):
        total = int((ref==label_id).sum())
        hit = int(((ref==label_id) & pred).sum())
        coverage.append(dict(vessel=NAMES[label_id], reference=total, covered=hit,
                             missed=total-hit, recall=hit/total))
    write_csv(out/'coverage.csv',coverage)
    draw(out,models,stats)


def draw(out,models,stats):
    fig = make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],
                        subplot_titles=['真实标注二值化后分段','Step 3 预测分段'])
    all_v = np.vstack([v for model,*_ in models for v,_,_ in model.values()])
    lo,hi = all_v.min(0),all_v.max(0)
    page = Figure(figsize=(14,10),facecolor=BG)
    def text(x,y,s,size=12,color='white'):
        page.text(x,y,s,va='center',fontsize=size,color=color)
    text(.045,.948,'MRA   /   '+out.name+'     •     Vessel branches and skeletons',22)
    text(.045,.90,'Same official ROI    /    Independent branch IDs    /    Superior oblique view',12,MUTED)
    angle=.52
    rot=np.array([[1,0,0],[0,np.cos(angle),np.sin(angle)],[0,-np.sin(angle),np.cos(angle)]])
    bounds=all_v@rot.T
    scale=min(870/np.ptp(bounds[:,0]),482/np.ptp(bounds[:,1]))
    origin=(bounds.min(0)+bounds.max(0))/2
    groups=[]
    for col,(model,sk,joints,ends,border,rows) in enumerate(models,1):
        x=.018+(col-1)*.49
        st=stats[col-1]
        text(x+.03,.835,('Reference' if col==1 else 'Prediction')+f"    /    {len(rows)} branches",17,'#68dfce')
        text(x+.03,.792,f"{len(sk)} skeleton voxels     {st['ends']} endpoints     {st['junctions']} junction clusters",11,MUTED)
        for i,(v,f,_) in model.items():
            color=to_hex(colorsys.hsv_to_rgb((.14+i*.618+col*.31)%1,.67,.96))
            PALETTE[i]=color
            r=rows[i-1]
            fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                color=color,showlegend=False,hovertemplate=f"{r['segment']} · {r['points']} 点<br>参考类别分布　{r['composition']}<extra></extra>"),1,col)
            groups.append('surface')
        ax=page.add_axes([x,.412,.473,.36])
        ax.imshow(projection(model,scale,origin=origin),origin='lower')
        ax.set_ylim(220,730)
        ax.axis('off')
        ax=page.add_axes([x,.077,.473,.34])
        ax.set(xlim=(0,940),ylim=(220,730),aspect='equal')
        ax.axis('off')
        for pts,title,c,size in [(sk,'骨架','#6eddd2',10),(joints,'分叉区','#ff9c47',32),
                                (ends,'内部端点','#ffffff',54),(border,'边界端点','#ff669c',58)]:
            q=(pts@rot.T-origin)*scale+470
            ax.scatter(*q[:,:2].T,c=c,s=size,edgecolors='none')
            fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',
                        name=title,marker=dict(color=c,size=np.sqrt(size)),showlegend=col==1),1,col)
            groups.append('points')
    axes={k+'axis':dict(visible=False,range=[a-1,b+1]) for k,a,b in zip('xyz',lo,hi)}
    fig.update_scenes(**axes,aspectmode='data',camera_eye=dict(x=0,y=-1.2,z=2.2),uirevision='mra')
    buttons=[]
    for title,opacity in [('分段与骨架',.22),('仅骨架',0),('仅分段',1)]:
        buttons.append(dict(label=title,method='restyle',args=[dict(
            visible=[opacity>0 if g=='surface' else opacity<1 for g in groups],
            opacity=[opacity if g=='surface' else 1 for g in groups])]))
    for tr,g in zip(fig.data,groups):
        if g=='surface':
            tr.opacity=.22
    fig.update_layout(paper_bgcolor=BG,font_color='white',title='MRA '+out.name+'　同 ROI 对照',
        margin=dict(l=10,r=10,t=120,b=65),legend=dict(orientation='h',y=-.03),
        updatemenus=[dict(type='buttons',direction='right',buttons=buttons,x=.95,y=1.15,
                          font_color=BG,bgcolor='white')])
    fig.add_annotation(x=.98,y=-.04,xref='paper',yref='paper',text='两侧独立编号 · 颜色不表示对应关系',showarrow=False)
    sync="""const g=document.getElementById('{plot_id}');let busy=false;
    g.on('plotly_relayout',e=>{if(busy)return;
    for(const [a,b] of [['scene','scene2'],['scene2','scene']]){
    if(e[a+'.camera']){busy=true;Plotly.relayout(g,{[b+'.camera']:e[a+'.camera']}).finally(()=>busy=false);break;}
    }});"""
    credit='TopCoW Challenge Organizers · TopCoW Training Data and External Testsets · https://doi.org/10.5281/zenodo.15692630'
    html=fig.to_html(post_script=sync,config={'displaylogo':False,'scrollZoom':True})
    (out/'compare.html').write_text(html.replace('</body>',f'<footer>{credit}</footer></body>'),encoding='utf8')
    text(.046,.074,'White: interior endpoints      /      Pink: ROI boundary endpoints      /      Orange: junction voxels',11)
    text(.046,.033,credit,9,MUTED)
    page.savefig(out/'comparison.png',dpi=145)
