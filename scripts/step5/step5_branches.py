"""001 MRA：先按二值骨架分段，再逐段对照完整多类标注。"""
import colorsys
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize
from skimage.measure import marching_cubes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .step5_features import ROOT, NAMES, N26, write_csv
from .step5_plot import PALETTE, BG, MUTED, projection

OUT=ROOT/'results/step5/001/branches'
FILE=ROOT/'annotations/TopCoW2024/cow_seg_labelsTr/topcow_mr_001.nii.gz'


def segment(mask, spacing):
    """分叉簇独立保留，剩余连通链编号。体积分区用掩膜内的多源最短路。"""
    sk=skeletonize(mask)
    degree=ndi.convolve(sk.astype(int),N26,mode='constant')-sk
    nodes,n=ndi.label(sk & (degree>=3),N26)
    ends=sk & (degree==1)
    chains,count=ndi.label(sk & (nodes==0),N26)
    region=propagate(mask,spacing,chains)
    print('voxels, skeleton, ends, junction clusters, branches:',mask.sum(),sk.sum(),ends.sum(),n,count)
    return sk,ends,nodes,chains,region


def propagate(mask,spacing,chains):
    """在已填充背景边框的掩膜内传播指定的骨架段编号。"""
    xyz=np.argwhere(mask)
    indices=np.full(mask.shape,-1,dtype=int)
    indices[mask]=np.arange(len(xyz))
    links=[]
    for delta in np.argwhere(N26)-1:
        if tuple(delta)<=(0,0,0):
            continue
        dest=indices[tuple((xyz+delta).T)]
        src=np.flatnonzero(dest>=0)
        links.append((src,dest[src],np.full(len(src),np.linalg.norm(delta*spacing))))
    i,j,w=[np.concatenate(a) for a in zip(*links)]
    graph=csr_matrix((w,(i,j)),shape=(len(xyz),)*2)
    seeds=chains[mask]
    dist,_,nearest=dijkstra(graph,indices=np.flatnonzero(seeds),directed=False,
                            min_only=True,return_predecessors=True)
    assert np.isfinite(dist).all()
    region=np.zeros_like(chains)
    region[mask]=seeds[nearest]
    assert np.array_equal(region>0,mask) and np.all(region[chains>0]==chains[chains>0])
    return region


def compare(ref,chains,region,nodes,ends,aff,out=OUT):
    """只在分段结束后统计参考类别。分叉区的骨架点不参与链上占比。"""
    rows=[]
    for i,box in enumerate(ndi.find_objects(chains),1):
        sel=chains[box]==i
        vals,cnt=np.unique(ref[box][sel],return_counts=True)
        top=cnt.argmax()
        p=np.argwhere(sel)
        near=np.unique(nodes[ndi.binary_dilation(chains==i,N26)])
        row=dict(segment=f'S{i:02}',points=len(p),endpoints=int(ends[box][sel].sum()),
                 junctions=' '.join(f'J{k:02}' for k in near if k),
                 dominant=NAMES.get(vals[top],'background'),fraction=cnt[top]/len(p),
                 composition=' / '.join(f"{NAMES.get(k, 'background')} ({v})" for k,v in zip(vals,cnt)),
                 volume_mm3=np.count_nonzero(region==i)*abs(np.linalg.det(aff[:3,:3])))
        rows.append(row)
    write_csv(out/'comparison.csv',rows)
    print('single label',sum(r['fraction']==1 for r in rows),'short <=2',sum(r['points']<=2 for r in rows))
    return rows


def surfaces(vol,aff):
    result={}
    for k,box in enumerate(ndi.find_objects(vol),1):
        if box is None:
            continue
        v,f,_,_=marching_cubes(np.pad(vol[box]==k,1).astype(float),.5)
        result[k]=(nib.affines.apply_affine(aff,v+[s.start-1 for s in box]),f,None)
    return result


def draw(gt,auto,colors,rows,sk,ends,nodes,chains,aff):
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],
                      subplot_titles=['二值骨架自动分段  /  45 段','官方多类别标注  /  10 类'])
    def xyz(p):return nib.affines.apply_affine(aff,np.argwhere(p))
    groups=[]
    for col,model in enumerate((auto,gt),1):
        for k,(v,f,_) in model.items():
            if col==1:
                r=rows[k-1]
                name=r['segment']
                info=f"{name} · {r['points']} 个骨架点<br>参考组成　{r['composition']}"
                color=colors[k]
            else:
                name=NAMES[k]
                color=PALETTE[name]
                info='官方标注　'+name
            fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                          name=name,color=color,hovertemplate=info+'<extra></extra>',showlegend=col==2),1,col)
            groups.append('auto' if col==1 else 'gt')
    for sel,name,color,size in [(chains>0,'骨架',None,3),(ends,'端点','#ffffff',6),(nodes>0,'分叉区','#ff9944',5)]:
        pts=xyz(sel)
        text=[f'S{i:02}' for i in chains[sel]] if color is None else [name]*len(pts)
        fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',name=name,
                      marker=dict(size=size,color=color or [colors[i] for i in chains[sel]]),
                      text=text,hovertemplate='%{text}<extra></extra>',visible=False),1,1)
        groups.append('sk')
    buttons=[]
    for title,opacity in [('分段表面',1),('表面 + 骨架',.18),('仅骨架',0)]:
        buttons.append(dict(label=title,method='update',args=[dict(
            visible=[(opacity!=1 if g=='sk' else opacity!=0 if g=='auto' else True) for g in groups],
            opacity=[opacity if g=='auto' else 1 for g in groups])]))
    picks=[dict(label='全部血管段',method='restyle',args=[{'opacity':1},list(range(len(auto)))])]
    for r in rows:
        picks.append(dict(label=r['segment']+' · '+r['dominant'],method='restyle',
                    args=[dict(opacity=[1 if j['segment']==r['segment'] else .07 for j in rows]),list(range(len(auto)))]))
    bounds=np.vstack([a[0] for a in gt.values()])
    for scene in ['scene','scene2']:
        axes={axis+'axis':dict(range=[v.min()-1,v.max()+1],visible=False) for axis,v in zip('xyz',bounds.T)}
        fig.update_layout(**{scene:dict(**axes,aspectmode='data',camera_eye=dict(x=0,y=-1.02,z=1.98),uirevision='001')})
    fig.update_layout(paper_bgcolor=BG,font_color='white',margin=dict(t=130,b=80,l=10,r=10),
        title='001　/　MRA　　血管段与解剖标注对照',
        updatemenus=[dict(type='buttons',direction='right',buttons=buttons,x=.29,xanchor='left',y=1.16,bgcolor='white',font_color=BG),
                     dict(buttons=picks,x=.74,xanchor='left',y=1.16,bgcolor='white',font_color=BG)],
        legend=dict(title='参考类别 / 骨架'))
    fig.add_annotation(x=.5,y=-.055,xref='paper',yref='paper',showarrow=False,
        text='联动旋转  ·  分段表面模式下可单独高亮  ·  下拉名称为事后对照的多数类别  ·  橙色分叉区 / 白色端点')
    sync="""const graph=document.getElementById('{plot_id}');let busy=false;
    graph.on('plotly_relayout',e=>{if(busy)return;
    for(const [a,b] of [['scene','scene2'],['scene2','scene']]){
      if(e[a+'.camera']){busy=true;Plotly.relayout(graph,{[b+'.camera']:e[a+'.camera']}).finally(()=>busy=false);break;}
    }});"""
    html=fig.to_html(post_script=sync,config={'displaylogo':False,'scrollZoom':True})
    credit='TopCoW Challenge Organizers · TopCoW Training Data and External Testsets · https://doi.org/10.5281/zenodo.15692630'
    (OUT/'compare.html').write_text(html.replace('</body>',f'<footer>{credit}</footer></body>'),encoding='utf8')
    # 三栏采用同一投影和缩放，中央显示原始骨架，避免表面遮挡分叉区。
    page=Figure(figsize=(18,8.6),facecolor=BG)
    def text(x,y,t,size=12,c='white'):
        page.text(x,y,t,fontsize=size,color=c,va='center')
    text(.035,.935,'001   /   MRA      •      Binary skeleton and vessel branches',24)
    text(.035,.87,'TopCoW     /     Full reference mask     /     Same physical scale and orientation',13,MUTED)
    c,s=np.cos(.52),np.sin(.52)
    rot=np.array([[1,0,0],[0,c,s],[0,-s,c]])
    pts=bounds@rot.T
    origin=(pts.min(0)+pts.max(0))/2
    scale=865/np.ptp(pts,axis=0).max()
    PALETTE.update(colors)
    for col,title in enumerate(['01   Anatomical labels','02   Skeleton and junctions','03   Automatic branches']):
        x=.012+col*.33
        text(x+.022,.777,title,16,'#67dcd4')
        ax=page.add_axes([x,.134,.324,.66])
        ax.set(xlim=(0,940),ylim=(0,940),aspect='equal')
        ax.axis('off')
        if col!=1:
            model=gt if not col else auto
            src={NAMES[k] if not col else k:v for k,v in model.items()}
            ax.imshow(projection(src,scale),origin='lower')
        else:
            for sel,color,size in [(sk,'#7adace',9),(nodes>0,'#ff9944',27),(ends,'white',44)]:
                q=(xyz(sel)@rot.T-origin)*scale+470
                ax.scatter(*q[:,:2].T,s=size,c=color,edgecolors='none')
        text(x+.022,.159,['10 annotated classes','10 ends   /   25 junction clusters','45 segments   /   independent colors'][col],12)
    text(.035,.098,'Orange: junction voxels     •     White: endpoints     •     Branch IDs do not encode anatomy.',11,MUTED)
    text(.035,.045,credit,10,MUTED)
    page.savefig(OUT/'overview.png',dpi=140)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    img=nib.load(FILE)
    ref=np.asarray(img.dataobj)
    box=ndi.find_objects((ref>0).astype('u1'))[0]
    box=tuple(slice(a.start-2,a.stop+2) for a in box)
    local=ref[box]
    aff=img.affine.copy()
    aff[:3,3]=nib.affines.apply_affine(img.affine,[a.start for a in box])
    sk,ends,nodes,chains,region=segment(local>0,img.header.get_zooms())
    for key,vol in dict(binary=local>0,skeleton=sk,junctions=nodes,chain_ids=chains,segments=region,endpoints=ends).items():
        full=np.zeros(img.shape,np.uint8)
        full[box]=vol
        file=OUT/(key+'.nii.gz')
        nib.save(nib.Nifti1Image(full,img.affine),file)
        check=nib.load(file)
        assert np.allclose(check.affine,img.affine) and np.array_equal(np.asarray(check.dataobj),full)
    assert np.count_nonzero(ref)==np.count_nonzero(region)
    rows=compare(local,chains,region,nodes,ends,aff)
    colors={i:to_hex(colorsys.hsv_to_rgb((.15+i*.618034)%1,.67,.96)) for i in range(1,len(rows)+1)}
    draw(surfaces(local,aff),surfaces(region,aff),colors,rows,sk,ends,nodes,chains,aff)


if __name__=='__main__':
    main()
