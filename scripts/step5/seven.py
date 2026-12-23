"""105 例分层七分类，python -m scripts.step5.seven。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from . import fuzzy as f

OUT=f.OUT.parent/'seven105'
NAMES=['ICA','BA','ACA','MCA','PCA','Acom','Pcom']
METHODS=['A','B','C','D']
SEEDS=[42,7,19,73,101]
ids=f.ids
Y=np.full(len(ids),-1)
for i,r in enumerate(f.rows):
    name=r['dominant'].split('-')[-1]
    if f.known[i] and name in NAMES and int(r['truth'])==[0,0,1,1,1,2,2][NAMES.index(name)]:
        Y[i]=NAMES.index(name)
valid=Y>=0
assert valid.sum()==3031 and np.array_equal(Y>=5,f.target.any(1))
x,y,z,d,ax,ay,az,length=map(f.col,['x','y','z','diameter_mm','axis_x','axis_y','axis_z','length_mm'])
X=np.column_stack([abs(x),y,z,d,ax,ay,az,np.log1p(length),f.col('bottleneck'),f.col('crosses'),
                   f.col('degree_min'),f.col('cycle'),f.col('border'),np.log1p(f.col('span_lr')),np.log1p(f.col('span_ap'))])
assert np.isfinite(X).all()
# 只从同病例的端点建立邻接矩阵，排除自身。
def adjacency():
    nodes={}
    for i,r in enumerate(f.rows):
        for end in ('source','target'):
            nodes.setdefault((ids[i],r[end]),set()).add(i)
    result=[]
    for end in ('source','target'):
        pairs=[(i,j) for i,r in enumerate(f.rows) for j in nodes[ids[i],r[end]] if i!=j]
        a,b=map(np.array,zip(*pairs))
        assert (ids[a]==ids[b]).all()
        result.append(csr_matrix((np.ones(len(a)),(a,b)),shape=(len(ids),len(ids))))
    return result

U,V=adjacency()
segments=f.read(OUT.parent/'acom_topology/segments.csv')
assert len(segments)==len(ids) and all((a['case'],a['edge'])==(b['case'],b['edge_id']) for a,b in zip(segments,f.rows))
factor=np.array([float(r['factor']) for r in segments])
ramp=f.ramp
mid=1-ramp(abs(x),.04,.18)
outer=ramp(abs(x),.19,.37)
front=ramp(y,-.05,.15)
thick=ramp(d,1.8,3.6)
side=(1-mid)*(1-outer)
# 固定形态和空间隶属度。交通段复用原解剖规则。
rule=np.column_stack([
    (.15+.85*side)*(.25+.75*thick)*(.55+.45*az),
    (.05+.95*mid)*(1-.9*front)*(.3+.7*thick)*(.5+.5*az),
    (.08+.92*mid)*(.12+.88*front)*(.5+.5*(1-thick)),
    (.05+.95*outer)*(.3+.7*ax),
    (.15+.85*(1-mid))*(1-.92*front)*(.3+.7*ax)*(1-.7*outer),
    f.RULE[:,0],f.RULE[:,1:].sum(1)])

def normalize(a):
    return a/np.maximum(a.sum(1,keepdims=True),1e-12)

def layers(soft,idx,topology):
    # 逐层分配剩余隶属度，不硬删除候选。主干先沿相邻段传播，再给分支和交通段评分。
    q=np.zeros_like(rule)
    q[idx]=soft
    base=(q+.015)**.42*(rule+.005)**.58
    out=np.zeros_like(base)
    remain=np.ones(len(ids))
    for lo,hi in [(0,2),(2,5),(5,7)]:
        part=base[:,lo:hi].copy()
        if topology:
            if lo==0:
                continuity=(U+V)@base[:,:2]
                part*=.75+.6*np.minimum(continuity,1)
            elif lo==2:
                support=(U+V)@out[:,:2]
                part*=.65+.95*np.minimum(support[:,[0,0,1]],1)
            else:
                a,b=U@out,V@out
                bridge=np.sqrt(a[:,2]*b[:,2])
                posterior=np.sqrt(np.maximum(a[:,0]*b[:,4],a[:,4]*b[:,0]))
                part[:,0]*=factor*(.5+1.8*np.minimum(bridge,1))
                part[:,1]*=.35+2*np.minimum(posterior,1)
        total=part.sum(1)+base[:,hi:].sum(1)
        out[:,lo:hi]=part*remain[:,None]/total[:,None]
        remain-=out[:,lo:hi].sum(1)
        if lo==0:
            # C、D 均使用第一层的空间定位，按病例估计 ICA 和 BA 的前后位置。
            for case in np.unique(ids[idx]):
                m=ids==case
                anchors=np.average(y[m],weights=out[m,0]**2),np.average(y[m],weights=out[m,1]**2)
                anterior=ramp(y[m],min(anchors)-.05,max(anchors)+.05)
                base[m,2]*=.45+.95*anterior
                base[m,4]*=1.4-.95*anterior
                base[m,5]*=.4+1.2*anterior
    return out[idx]

def infer(tr,te,seed):
    train,test=np.isin(ids,tr),np.isin(ids,te)
    scaler=StandardScaler().fit(X[train])
    a,b=scaler.transform(X[train]),scaler.transform(X[test])
    km=KMeans(7,n_init=10,random_state=seed).fit(a)
    centers=km.cluster_centers_
    for _ in range(100):
        w=f.memberships(a,centers,1.35)**1.35
        new=(w.T@a)/w.sum(0)[:,None].clip(1e-12)
        delta=abs(new-centers).max()
        centers=new
        if delta<1e-4:break
    # 仅用训练折做一对一簇命名，最大化软 Dice 之和。
    def align(w,t):
        known=valid[train]
        truth=np.eye(7)[Y[train][known]]
        hit=w[known].T@truth
        dice=2*hit/(w[known].sum(0)[:,None]+truth.sum(0)).clip(1e-12)
        rows,cols=linear_sum_assignment(-dice)
        return t[:,rows[np.argsort(cols)]]
    hard=align(np.eye(7)[km.labels_],np.eye(7)[km.predict(b)])
    soft=align(f.memberships(a,centers,1.35),f.memberships(b,centers,1.35))
    result=np.stack([hard,soft,layers(soft,test,False),layers(soft,test,True)],axis=1)
    assert np.allclose(result.sum(2),1) and np.isfinite(result).all()
    return test,result

def comm(s,idx):
    side=x[idx,None]<0
    return np.stack([s[:,:,5],s[:,:,6]*side,s[:,:,6]*~side],axis=2)

def peaks(scores,patients):
    return np.stack([scores[ids==i].max(0) for i in patients])

def run(seed,metrics,matrices,records,calls):
    scores=np.zeros((len(ids),4,7))
    picks=np.zeros((len(ids),4,3),bool)
    patient=np.zeros((105,4,3),bool)
    fold=np.zeros(105,int)
    for k,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(f.cases),1):
        inner=np.zeros_like(picks,dtype=float)
        for a,b in KFold(3,shuffle=True,random_state=seed).split(tr):
            idx,r=infer(tr[a],tr[b],seed)
            inner[idx]=comm(r,idx)
        idx,r=infer(tr,te,seed)
        scores[idx]=r
        fold[te]=k
        sel=np.isin(ids,tr)&f.known
        et=f.cutoffs(f.target[sel],inner[sel].transpose(0,2,1),False).T
        pt=f.cutoffs(f.present[tr],peaks(inner,tr).transpose(0,2,1),True).T
        picks[idx]=comm(r,idx)>=et
        peak=peaks(comm(scores,slice(None)),te)
        patient[te]=peak>=pt
        for h,i in enumerate(te):
            for j,key in enumerate(METHODS):
                for l,label in enumerate(f.NAMES):
                    calls.append(dict(seed=seed,fold=k,case=f.cases[i],method=key,artery=label,
                        official=int(f.present[i,l]),pred=int(patient[i,j,l]),peak=peak[h,j,l],
                        patient_threshold=pt[j,l],edge_threshold=et[j,l]))
    assert (fold>0).all()
    pred=scores.argmax(2)
    for i,r in enumerate(f.rows):
        records.append(dict(seed=seed,case=r['case'],fold=fold[ids[i]],edge=r['edge_id'],
            reference=NAMES[Y[i]] if valid[i] else 'excluded',**{key:NAMES[pred[i,j]] for j,key in enumerate(METHODS)}))
    for j,key in enumerate(METHODS):
        def log(task,label,y,p):
            metrics.append(dict(seed=seed,method=key,task=task,label=label,**f.stats(y,p)))
        cm=confusion_matrix(Y[valid],pred[valid,j],labels=range(7))
        for l,label in enumerate(NAMES):
            matrices.append(dict(seed=seed,method=key,reference=label,**dict(zip(NAMES,cm[l]))))
            log('seven',label,Y[valid]==l,pred[valid,j]==l)
        for l,label in enumerate(f.NAMES):
            log('screen',label,f.target[f.known,l],picks[f.known,j,l])
            log('patient',label,f.present[:,l],patient[:,j,l])
    print(seed,flush=True)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=[[] for _ in range(4)]
    for seed in SEEDS:run(seed,*data)
    for name,rows in zip(['metrics','confusion','edges','patients'],data):
        f.write_csv(OUT/(name+'.csv'),rows)
    summary=[]
    for key in METHODS:
        for task,labels in [('seven',NAMES+['Macro']),('screen',f.NAMES),('patient',f.NAMES)]:
            for label in labels:
                row=dict(method=key,task=task,label=label)
                for field in ['precision','recall','specificity','f1','balanced']:
                    v=[np.mean([r[field] for r in data[0] if r['seed']==s and r['task']==task and
                        r['method']==key and (label=='Macro' or label==r['label'])]) for s in SEEDS]
                    row[field]=np.mean(v)
                    row[field+'_sd']=np.std(v,ddof=1)
                summary.append(row)
    f.write_csv(OUT/'summary.csv',summary)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()


def report():
    from matplotlib.figure import Figure
    from matplotlib import rcParams,font_manager
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    rcParams['font.sans-serif']=[s for s in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC') if s in font_manager.get_font_names()]+['DejaVu Sans']
    table=f.read(OUT/'summary.csv')
    records=f.read(OUT/'edges.csv')
    matrices=f.read(OUT/'confusion.csv')
    calls=f.read(OUT/'patients.csv')
    assert len(records)==len(ids)*5 and len(calls)==105*3*4*5
    for s in SEEDS:
        group=[r for r in records if int(r['seed'])==s]
        assert len(set((r['case'],r['edge']) for r in group))==len(ids)
        assert len(set((r['case'],r['fold']) for r in group))==105
        for key in METHODS:
            cm=confusion_matrix([r['reference'] for r in group],[r[key] for r in group],labels=NAMES)
            assert cm.sum()==3031 and np.array_equal(cm,[[int(r[n]) for n in NAMES] for r in matrices if int(r['seed'])==s and r['method']==key])
    page=Figure(figsize=(14,7),facecolor='white')
    page.subplots_adjust(left=.075,right=.975,top=.78,bottom=.18,wspace=.32)
    page.text(.045,.915,'105 例 MRA    /    七类血管段识别',fontsize=21,color='#163552')
    page.text(.045,.846,'A  直接 K-means       B  直接 FCM       C  分层 FCM 与解剖规则       D  分层模型加入邻接约束',fontsize=12)
    for i in range(2):
        ax=page.add_subplot(1,2,i+1)
        if i==0:
            labels=NAMES+['Macro']
            values=np.array([[float(r['f1']) for r in table if r['method']==key and r['task']=='seven'] for key in METHODS]).T
            cols=METHODS
            title='各类 F1   /   五次重复均值'
        else:
            labels=cols=NAMES
            cm=np.array([[int(r[n]) for n in NAMES] for r in matrices if r['method']=='D']).reshape(5,7,7).sum(0)
            values=normalize(cm)
            title='D 组混淆矩阵   /   行为参考类别，列为预测类别'
        ax.imshow(values,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(len(cols)),cols)
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title(title,pad=13,fontsize=12)
        for (a,b),v in np.ndenumerate(values):
            ax.text(b,a,f'{v:.3f}' if not i else f'{v:.1%}',ha='center',va='center',color='white' if v>.53 else '#122943',fontsize=10)
        for sp in ax.spines.values():sp.set_visible(False)
    page.text(.045,.065,'每次按患者五折验证，3031 条可评价骨架段。Pcom 合并左右两侧。Macro 为七类 F1 等权平均。',fontsize=11)
    page.savefig(OUT/'comparison.png',dpi=170)
    case=[r for r in records if r['case']=='028' and r['seed']=='42']
    pts=f.read(f.ROOT/'results/step4/028/after/points.csv')
    fig=make_subplots(rows=1,cols=3,specs=[[dict(type='scene')]*3],subplot_titles=['参考标签投票','B · 直接 FCM','D · 分层与拓扑'])
    colors=dict(zip(NAMES+['excluded'],['#61c3ff','#cb9aff','#75db94','#ffac72','#f589bf','#ff4855','#ffde50','#79808a']))
    for j,key in enumerate(['reference','B','D']):
        shown=set()
        for r in case:
            label=r[key]
            p=np.array([[float(a[k+'_mm']) for k in 'xyz'] for a in pts if a['edge_id']==r['edge']])
            original=next(a for a in f.rows if a['case']=='028' and a['edge_id']==r['edge'])
            assert abs(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()-float(original['length_mm']))<.001
            fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',legendgroup=label,
                name=label,showlegend=j==0 and label not in shown,line=dict(color=colors[label],width=8),
                hovertemplate='E'+r['edge']+' · '+label+'<extra></extra>'),row=1,col=j+1)
            shown.add(label)
    fig.update_scenes(aspectmode='data',xaxis_visible=False,yaxis_visible=False,zaxis_visible=False,
                      camera=dict(eye=dict(x=0,y=-.7,z=1.8)))
    fig.update_layout(title='028  /  Step 4 骨架 · 七分类对照 · seed 42',paper_bgcolor='#112135',font_color='white',
                      legend=dict(orientation='h'),margin=dict(l=5,r=5,b=5,t=110))
    fig.write_html(OUT/'028.html',include_plotlyjs=True,post_script="""let busy=false;const el=document.getElementById('{plot_id}');
    el.on('plotly_relayout',ev=>{if(busy)return;let k=Object.keys(ev).find(s=>/^scene[23]?[.]camera$/.test(s));
    if(!k)return;busy=true;let p={};for(let s of ['scene','scene2','scene3'])if(s+'.camera'!==k)p[s+'.camera']=ev[k];
    Plotly.relayout(el,p).finally(()=>busy=false)})""")


if __name__=='__main__':report()
