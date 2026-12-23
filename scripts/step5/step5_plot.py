"""交互式表面及主路径，静态图以相同物理比例展示两个原生空间。"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from matplotlib import colors
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter

PALETTE = dict(zip('BA R-PCA L-PCA R-ICA R-MCA L-ICA L-MCA R-Pcom L-Pcom Acom R-ACA L-ACA 3rd-A2'.split(),
                   '#b398fc #26c0b4 #7ae5aa #448cea #38cbff #ff754d #f9af58 #ffda42 #cee962 #fff9e0 #f45e9e #efadce #ced6df'.split()))
BG = '#0a1829'
MUTED = '#a6bed4'


def projection(model, scale, size=940, origin=None):
    """俯视略带倾角。三角面密集采样后用深度缓冲求可见表面和光照。"""
    c, s = np.cos(.52), np.sin(.52)
    rotate = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    points = np.vstack([v for v, _, _ in model.values()]) @ rotate.T
    if origin is None:
        origin = (points.min(0)+points.max(0))/2
    depth = np.full((size, size), -np.inf)
    image = np.zeros((size, size, 3))
    for name, (v, f, _) in model.items():
        triangles = ((v @ rotate.T-origin)*scale+size/2)[f]
        a, b, d = triangles.transpose(1, 0, 2)
        n = int(np.ceil(np.max(np.linalg.norm(np.diff(triangles, axis=1), axis=-1))*1.6))
        grid = np.array([(i, j) for i in range(n+1) for j in range(n+1-i)])/n
        for batch in np.array_split(grid, max(1, len(grid)//12)):
            q = a + batch[:, :1, None]*(b-a) + batch[:, 1:, None]*(d-a)
            x, y, z = q.reshape(-1, 3).T
            ix = y.astype(int), x.astype(int)
            np.maximum.at(depth, ix, z)
            visible = depth[ix] == z
            image[ix[0][visible], ix[1][visible]] = colors.to_rgb(PALETTE[name])
    mask = np.isfinite(depth)
    surface = gaussian_filter(np.where(mask, depth, 0.), 2.5)/np.maximum(gaussian_filter(mask.astype(float), 2.5), 1e-6)
    dy, dx = np.gradient(surface)
    light = np.clip((1+.42*dx-.55*dy)/np.sqrt(1+dx**2+dy**2)/1.22, 0, 1)
    shade = image*(.49+.55*light[..., None]) + .19*light[..., None]**14
    shade[~mask] = colors.to_rgb(BG)
    return shade.clip(0, 1)


def render(out, case, rows, models):
    fig = make_subplots(rows=1, cols=2, specs=[[{'type':'scene'}]*2],
                        subplot_titles=['CTA   /   native RAS (mm)', 'MRA   /   native RAS (mm)'])
    seen = set()
    surfaces = []
    for col, (mod, model) in enumerate(models.items(), 1):
        for name, (v, f, path) in model.items():
            row = next(r for r in rows if r['vessel']==name and r['modality']==mod)
            note = f"{mod} · {name}<br>Volume {row['volume_mm3']:.1f} mm³"
            if path is not None:
                note += f"<br>Path {row['length_mm']:.2f} mm<br>Mean Ø {row['mean_diameter_mm']:.2f} mm<br>Tortuosity {row['tortuosity']:.2f}"
            surfaces.append(len(fig.data))
            fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
                          color=PALETTE[name], name=name, legendgroup=name, showlegend=name not in seen,
                          hovertemplate=note+'<extra></extra>'), 1, col)
            seen.add(name)
            if path is not None:
                pts, diam = path
                fig.add_trace(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='lines+markers',
                              marker=dict(size=2, color=diam, colorscale='Viridis', cmin=0, cmax=6),
                              line=dict(width=5, color=PALETTE[name]), legendgroup=name,
                              name=name, showlegend=False, customdata=diam,
                              hovertemplate=name+' · Ø %{customdata:.2f} mm<extra></extra>'), 1, col)
    fig.update_scenes(aspectmode='data', camera_eye=dict(x=0, y=-.95, z=1.65),
                      xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
    buttons = [dict(label=title, method='restyle', args=[{'opacity':value}, surfaces])
               for title, value in [('Surface', 1), ('Translucent', .24), ('Paths', 0)]]
    fig.update_layout(title=f'TopCoW   /   {case}    ·    Full reference labels', paper_bgcolor=BG,
                      font_color='white', margin=dict(l=10,r=10,t=100,b=70),
                      updatemenus=[dict(type='buttons', direction='right', x=0, y=-.02, xanchor='left',
                                        font_color=BG, bgcolor='white', buttons=buttons)])
    fig.add_annotation(text='Drag to rotate   ·   Double-click a vessel to isolate   ·   Path markers show local diameter',
                       x=1, y=-.06, xref='paper', yref='paper', showarrow=False, font_color=MUTED, xanchor='right')
    html = fig.to_html(include_plotlyjs=True, config={'displaylogo':False})
    credit = ('<footer style="font:13px sans-serif;text-align:center;padding:10px">TopCoW Challenge Organizers · '
              '<a href="https://doi.org/10.5281/zenodo.15692630">TopCoW Training Data and External Testsets</a>'
              ' · Non-commercial use with attribution. Commercial use requires permission.</footer>')
    (out/'vessels.html').write_text(html.replace('</body>', credit+'</body>'), encoding='utf-8')
    static(out, case, rows, models)


def static(out, case, rows, models):
    fig = Figure(figsize=(16, 9), facecolor=BG)
    def txt(x, y, text, size=12, color='white', weight='normal', align='left'):
        fig.text(x, y, text, color=color, fontsize=size, weight=weight, ha=align, va='center')
    txt(.042,.932,f'TopCoW    /    {case}      +      VESSEL MORPHOMETRY',13,'#65dace','bold')
    txt(.04,.858,'Circle of Willis',32,weight='bold')
    txt(.042,.79,'Full multiclass annotations   /   Superior oblique view   /   Same scale',13,MUTED)
    span = max(np.linalg.norm(np.ptp(np.vstack([v for v, _, _ in m.values()]), axis=0)) for m in models.values())
    scale = 890/span
    for idx, (mod, m) in enumerate(models.items()):
        x = .02+idx*.324
        ax = fig.add_axes([x,.17,.324,.576])
        ax.imshow(projection(m, scale), origin='lower')
        ax.axis('off')
        txt(x+.022,.694,mod,17,weight='bold')
        txt(x+.022,.651,f'{len(m)} labels',11,MUTED)
        ax.plot([68,68+10*scale],[50,50],lw=2,color='white')
        ax.text(68,76,'10 mm',color=MUTED,fontsize=10)
    txt(.694,.855,'Main path length  /  mm',17,weight='bold')
    for x, label in zip([.694,.852,.949],['VESSEL','CTA','MRA']):
        txt(x,.783,label,11,MUTED,'bold','left' if x==.694 else 'right')
    for k, name in enumerate(PALETTE):
        y=.73-k*.044
        txt(.694,y,'●',13,PALETTE[name])
        txt(.718,y,name,12)
        for x, mod in zip([.852,.949],models):
            r = next(r for r in rows if r['vessel']==name and r['modality']==mod)
            txt(x,y,f"{r['length_mm']:.1f}" if 'length_mm' in r else '—',12,
                'white' if r['annotated'] else MUTED,align='right')
    txt(.042,.102,'R = patient right   /   L = patient left      •      Native spaces, no registration      •      —  no measured path',12,MUTED)
    txt(.042,.05,'TopCoW Challenge Organizers   ·   TopCoW Training Data and External Testsets   ·   doi.org/10.5281/zenodo.15692630',10,MUTED)
    fig.savefig(out/'overview.png',dpi=150)
