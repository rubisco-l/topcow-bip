"""按同一中心线对照三维聚类与事后解剖标签。"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from .step5_features import write_csv

BG='#0a192a'
INK='#edf5ff'
DIM='#a2b9ce'
C=['#3ddaca','#ffae65','#c299ff']
T=['#559aff','#ef7697','#fae064','#7a8da1']
TITLES=['Supply trunks','Cerebral arteries','Communicating','Unassigned']
CREDIT='TopCoW Challenge Organizers · TopCoW Training Data and External Testsets · doi.org/10.5281/zenodo.15692630'


def render(out,case,g,rows,labels,results,truth,classes):
    x,pred=results['E']
    paths=[e['mm'] for _,_,e in g.edges(data=True)]
    pca=PCA(n_components=2)
    pc=pca.fit_transform(x)
    write_csv(out/'pca.csv',[dict(edge_id=j,pc1=a,pc2=b) for j,(a,b) in enumerate(pc)])
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],
        subplot_titles=['K-means 分簇 · 颜色为簇编号','官方标注沿中心线投票 · 灰色为未定'])
    for col in [1,2]:
        for j,q in enumerate(paths):
            r=rows[j]
            info=(f"E{j:02} · {r['length_mm']:.2f} mm · 平均直径 {r['diameter_mm']:.2f} mm"
                  f"<br>参考：{labels[j]['reference']}<br>{labels[j]['composition']}")
            fig.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='lines',
                line=dict(width=8,color=C[pred[j]] if col==1 else T[truth[j]]),
                name=f'E{j:02}',showlegend=False,hovertemplate=info+'<extra></extra>'),1,col)
    buttons=[]
    for key in 'EDCBA':
        group=results[key][1]
        buttons.append(dict(label=key,method='restyle',args=[{'line.color':[C[k] for k in group],
            'hovertext':['簇 '+str(k+1) for k in group]},list(range(len(paths)))]))
    fig.update_scenes(xaxis_visible=False,yaxis_visible=False,zaxis_visible=False,
                      aspectmode='data',camera_eye=dict(x=0,y=-.9,z=1.8),uirevision='same')
    fig.update_layout(paper_bgcolor=BG,font_color=INK,margin=dict(l=5,r=5,t=120,b=110),
        title=f'MRA {case}　/　Step 5　血管段聚类',updatemenus=[dict(buttons=buttons,type='buttons',
        direction='right',bgcolor='white',font_color=BG,x=.93,y=1.16)])
    for offset,names,colors in [(.23,['簇 1','簇 2','簇 3'],C),(.77,classes+['未定'],T)]:
        fig.add_annotation(x=offset,y=-.055,xanchor='center',xref='paper',yref='paper',showarrow=False,
            text='　'.join(f'<span style="color:{c}">● {k}</span>' for k,c in zip(names,colors)))
    fig.add_annotation(x=.5,y=-.115,xref='paper',yref='paper',showarrow=False,
        text='A 几何　 B 加位置　 C 加方向　 D 加拓扑　 E 加截面　｜　各方案独立聚类，簇编号没有固定解剖含义')
    sync="""const g=document.getElementById('{plot_id}');let busy=false;
    g.on('plotly_relayout',e=>{if(busy)return;
    for(const [a,b] of [['scene','scene2'],['scene2','scene']]){
    if(e[a+'.camera']){busy=true;Plotly.relayout(g,{[b+'.camera']:e[a+'.camera']}).finally(()=>busy=false);break;}
    }});"""
    html=fig.to_html(post_script=sync,config={'displaylogo':False,'scrollZoom':True})
    (out/'compare.html').write_text(html.replace('</body>',f'<footer>{CREDIT}</footer></body>'),encoding='utf8')
    for tag in ('D','E'):
        snapshot(out,case,paths,truth,tag,*results[tag])


def snapshot(out,case,paths,truth,tag,x,pred):
    pca=PCA(n_components=2)
    pc=pca.fit_transform(x)
    page=Figure(figsize=(15,9),facecolor=BG)
    def text(x,y,t,size=12,c=INK):
        page.text(x,y,t,fontsize=size,color=c,va='center')
    text(.045,.937,f'{case}    /    MRA      •      Vessel edge clustering',23)
    text(.045,.887,f'Step 4 optimized mask    /    {len(paths)} edges    /    K = 3    /    {tag}: {x.shape[1]} features',12,DIM)
    text(.045,.808,'01    K-means clusters',16)
    text(.373,.808,'02    Reference votes',16)
    text(.704,.808,'03    Feature space',16)
    for i,colors in enumerate([C,T]):
        ax=page.add_axes([.03+.33*i,.32,.315,.44])
        for j,q in enumerate(paths):
            ax.plot(q[:,0],.87*q[:,1]+.49*q[:,2],color=colors[(pred,truth)[i][j]],lw=3.6,solid_capstyle='round')
        ax.axis('equal')
        ax.axis('off')
        for k,col in enumerate(colors):
            n=int((pred==k).sum() if i==0 else (truth==(k if k<3 else -1)).sum())
            text(.045+.33*i,.267-.045*k,'●  '+(f'Cluster {k+1}' if not i else TITLES[k])+f'    {n}',12,col)
    ax=page.add_axes([.724,.43,.232,.303],facecolor='#102940')
    ax.tick_params(colors=DIM)
    ax.spines[:].set_visible(False)
    ax.grid(alpha=.1)
    for j,(a,b) in enumerate(pc):
        ax.scatter(a,b,s=78,color=C[pred[j]],edgecolors=T[truth[j]],linewidths=1.8)
    text(.705,.372,'PCA  /  PC1 + PC2: %.1f%% variance'%(100*pca.explained_variance_ratio_.sum()),11,DIM)
    text(.705,.317,'Reference counts by cluster',12)
    mat=confusion_matrix(truth,pred,labels=[0,1,2])
    for col in range(3):
        text(.845+.045*col,.27,f'C{col+1}',11,C[col])
        for k in range(3):
            text(.845+.045*col,.226-.043*k,str(mat[k,col]),12)
    for k in range(3):
        text(.705,.226-.043*k,TITLES[k],10,T[k])
    text(.045,.046,CREDIT,9,DIM)
    page.savefig(out/('overview.png' if tag=='E' else 'overview_D.png'),dpi=145)
    # 仅显示聚类中心中选定的标准化特征，零线表示全病例均值。
    dims=[0,1,2,3,7,11,12,13,14]
    names=['Length','Diameter','Diameter SD','Tortuosity','Position','Min degree','Max degree','In cycle','Diameter ratio']
    centers=np.stack([x[pred==k].mean(0) for k in range(3)])[:,dims]
    radar=Figure(figsize=(9,8),facecolor=BG)
    ax=radar.add_axes([.19,.19,.62,.64],projection='polar',facecolor='#122940')
    a=np.linspace(0,2*np.pi,len(dims),endpoint=False)
    ax.set_xticks(a,names,color=INK)
    ax.tick_params(pad=14)
    lim=max(2,np.ceil(abs(centers).max()))
    ax.set_ylim(-lim,lim)
    ax.set_yticks(np.arange(-lim+1,lim+1))
    ax.tick_params(axis="y",labelcolor=DIM)
    ax.grid(alpha=.28)
    for k,row in enumerate(centers):
        ax.plot(np.r_[a,a[0]],np.r_[row,row[0]],color=C[k],lw=2,label=f'Cluster {k+1}')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.24),ncol=3,labelcolor=INK,frameon=False)
    radar.suptitle(f'{case}   /   {tag}    Cluster means (z-scores)',color=INK,fontsize=17,y=.95)
    radar.savefig(out/f'centers_{tag}.png',dpi=130)
