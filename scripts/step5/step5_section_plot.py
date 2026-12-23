"""导出三维交互浏览器和课程实验图。"""
import json
from pathlib import Path
import numpy as np
from plotly.offline import get_plotlyjs
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BG, PANEL, TEXT, MUTED = '#08192a','#10283e','#f1f6fa','#a6c1d3'
CYAN, GOLD, PINK = '#44e2d0','#ffc566','#ff819a'


def restore(q, p):
    z = q[:,0]+1j*q[:,1]
    coeff = np.fft.fft(z)
    coeff[np.argsort(abs(np.fft.fftfreq(len(z))),kind='stable')[p:]] = 0
    f = np.fft.ifft(coeff)
    return np.c_[f.real,f.imag]


def close(q):
    return np.vstack([q,q[0]])


def render(views, out):
    def convert(a):
        if isinstance(a,np.ndarray):
            return np.round(a,5).tolist()
        return a.item()
    template = Path(__file__).with_name('sections.html').read_text(encoding='utf8')
    html = template.replace('/*PLOTLY*/',get_plotlyjs()).replace('/*DATA*/',json.dumps(views,default=convert))
    (out/'explore.html').write_text(html,encoding='utf8')
    for font in ('Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC','SimHei'):
        if font in font_manager.get_font_names():
            rcParams['font.sans-serif'] = [font,'DejaVu Sans']
            break
    rcParams.update({'text.color':TEXT, 'axes.unicode_minus':False,'font.size':11})
    preview(views['MRA R-PCA'],out)


def preview(view,out):
    fig = Figure(figsize=(16,10),facecolor=BG)
    def text(x,y,s,size=12,c=TEXT):
        fig.text(x,y,s,fontsize=size,color=c,va='center')
    def panel(rect):
        a = fig.add_axes(rect,facecolor=PANEL)
        a.tick_params(colors=MUTED,labelsize=10,length=0,pad=6)
        a.spines[:].set_visible(False)
        a.grid(color=MUTED,alpha=.12)
        return a
    text(.045,.947,'001    /    MRA     •     右大脑后动脉  R-PCA',23)
    text(.046,.902,'完整多类别标注     /     沿三维中心线提取正交切面     /     长度单位 mm',12,MUTED)
    text(.714,.944,'TopCoW    /    BIP      +      LAB 07',15,CYAN)
    valid = [s for s in view['sections'] if s['m']['status']=='ok']
    cuts = [min(valid,key=lambda s:abs(s['m']['s_mm']-pos)) for pos in (9,22,35)]
    current = cuts[1]
    ax = fig.add_axes([-.015,.375,.48,.51],projection='3d',facecolor=BG,computed_zorder=False)
    v = view['verts']
    faces = v[view['faces']]
    ax.add_collection3d(Poly3DCollection(faces,facecolors='#51bfc9',alpha=.28,linewidths=0,
                                         shade=True,zorder=1))
    ax.plot(*view['line'].T,color='white',lw=1.2,zorder=2)
    for k,(sec,col) in enumerate(zip(cuts,[PINK,GOLD,CYAN])):
        o = view['line'][sec['m']['point']]
        uv = sec['axes'][:2]
        plane = o + 3.2*np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) @ uv
        ax.add_collection3d(Poly3DCollection([plane],facecolors=col,edgecolors=col,alpha=.27,zorder=3))
        ax.plot(*(o+close(sec['q'])@uv).T,color=col,lw=2.4,zorder=4)
        ax.text(*(o+3.9*uv[1]),'ABC'[k],color=col,fontsize=16,zorder=5)
    ax.set_box_aspect(np.ptp(v,axis=0),zoom=1.14)
    ax.auto_scale_xyz(*v.T)
    ax.view_init(37,-78)
    ax.set_axis_off()
    text(.045,.833,'01    三维表面与中心线',15)
    text(.472,.833,'02    横截面轮廓',15)
    text(.65,.833,'实测轮廓',11,CYAN)
    text(.72,.833,'等二阶矩椭圆',11,GOLD)
    for i,(sec,col) in enumerate(zip(cuts,[PINK,GOLD,CYAN])):
        x = .47+i*.17
        m = sec['m']
        a = panel([x,.568,.144,.23])
        a.fill(*sec['q'].T,color=CYAN,alpha=.14)
        a.plot(*close(sec['q']).T,color=CYAN,lw=2)
        a.plot(*sec['e'].T,'--',color=GOLD,lw=1.6)
        a.scatter(*sec['c'],s=16,color='white')
        a.set(xlim=(-2.4,2.4),ylim=(-2.4,2.4),xticks=[-2,0,2],yticks=[-2,0,2])
        text(x,.512,f"{'ABC'[i]}    {m['s_mm']:.1f} mm",13,col)
        text(x,.475,f"等效直径   {m['equivalent_mm']:.2f} mm",11)
        text(x,.44,f"圆形度       {m['circularity']:.3f}",11,MUTED)
    text(.045,.37,'03    沿程直径对照',15)
    text(.252,.37,'等效直径',11,CYAN)
    text(.33,.37,'距离变换',11,GOLD)
    a = panel([.054,.14,.345,.186])
    for key,col in zip(['equivalent_mm','edt_mm'],[CYAN,GOLD]):
        a.plot([s['m']['s_mm'] for s in valid],[s['m'][key] for s in valid],color=col,lw=1.7)
    for s,col in zip(cuts,[PINK,GOLD,CYAN]):
        a.axvline(s['m']['s_mm'],color=col,ls=':',lw=1.4)
    text(.055,.094,'距主路径起点的弧长  /  mm',10,MUTED)
    text(.47,.37,'04    B 截面边界签名',14)
    a = panel([.474,.14,.203,.186])
    d = current['q']-current['c']
    a.scatter(np.degrees(np.arctan2(d[:,1],d[:,0]))%360,np.linalg.norm(d,axis=1),s=8,c=CYAN)
    a.set(xticks=[0,90,180,270,360],xlim=(-5,365))
    text(.472,.094,'极角（度）与质心半径（mm）',10,MUTED)
    text(.722,.37,'05    傅里叶轮廓重建',14)
    a = panel([.722,.14,.232,.186])
    for i,k in enumerate((2,4,10)):
        for z,col in [(current['q'],CYAN),(restore(current['q'],k),GOLD)]:
            q = close(z)-current['c']
            a.plot(q[:,0]+i*4.3,q[:,1],color=col,lw=1.4)
        a.text(i*4.3,-2.7,f'P={k}',ha='center',fontsize=10)
    a.set_aspect('equal',adjustable='datalim')
    a.set(xticks=[],yticks=[])
    text(.72,.094,'青色为实测，黄色为低频重建',10,MUTED)
    text(.045,.038,'TopCoW Challenge Organizers   ·   TopCoW Training Data and External Testsets   ·   doi.org/10.5281/zenodo.15692630',9,MUTED)
    fig.savefig(out/'preview.png',dpi=160)
