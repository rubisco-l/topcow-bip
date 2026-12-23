"""校验解析形状、点位对齐、切面正交性及 Fourier 误差。"""
import csv
import numpy as np
from .step5_sections import describe, cut, OUT, P
from .step5_section_plot import restore

for a,b in [(2,2), (3,1.5)]:
    t=np.linspace(0,2*np.pi,2001)
    stats,q,_,c=describe(np.c_[a*np.cos(t),b*np.sin(t)]+[1.2,-3.4])
    assert np.allclose(c,[1.2,-3.4])
    assert np.allclose([stats['area_mm2'],stats['major_mm'],stats['minor_mm']],
                       [np.pi*a*b,2*a,2*b],rtol=1e-5)
    assert abs(stats['eccentricity']-np.sqrt(1-(b/a)**2))<1e-5
    if a==b:
        assert abs(stats['circularity']-1)<1e-5
    for p in P:
        err=np.sqrt(np.mean(np.sum((q-restore(q,p))**2,axis=1)))
        assert abs(err-stats[f'fd{p}_rmse_mm'])<1e-8

x,y,z=np.ogrid[-40:41,-40:41,-4:5]
mask=(x*x+y*y+0*z<=20**2)
affine=np.diag([.1,.1,.5,1])
affine[:3,3]=[-4,-4,-2]
contour,reason=cut(mask,np.linalg.inv(affine),np.zeros(3),np.eye(3))
assert reason=='valid' and abs(describe(contour)[0]['equivalent_mm']-4)<.05

def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
points=load(OUT.parent/'centerlines_ras.csv')
rows=load(OUT/'sections.csv')
assert len(rows)==len(points)==1077
for r,o in zip(rows,points):
    assert all(r[k]==o[k] for k in ('modality','vessel','point'))
    assert all(r['center_'+k]==o[k+'_mm'] for k in 'xyz')
    axes=np.array([[float(r[p+'_'+k]) for k in 'xyz'] for p in ('u','v','normal')])
    assert np.allclose(axes @ axes.T,np.eye(3),atol=2e-5)
    if r['status']=='ok':
        assert 0<float(r['circularity'])<=1 and 0<=float(r['eccentricity'])<=1
        assert np.all(np.diff([float(r[f'fd{p}_rmse_mm']) for p in P])<=0)
for s in load(OUT/'summary.csv'):
    keep=[r for r in rows if r['status']=='ok' and r['modality']==s['modality'] and r['vessel']==s['vessel']]
    assert len(keep)==int(s['included'])
    assert abs(np.mean([float(r['equivalent_mm']) for r in keep])-float(s['mean_equivalent_mm']))<1e-5
print('Analytical shapes, cylinder, centerlines, frames, summary and FFT checks passed.')
