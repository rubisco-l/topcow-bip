"""运行第五步后，复核 001 两模态的坐标、标签和测量值。"""
import csv

import nibabel as nib
import numpy as np

from .step5_features import ROOT, main_path


def read_table(name):
    with (ROOT/'results/step5/001'/name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def check():
    # 各向异性直线和孤立体素，防止把体素数当物理距离。
    line = np.zeros((9, 5, 5), bool)
    line[1:8, 2, 2] = True
    stats, _ = main_path(line, np.diag([2., 1., 1., 1.]))
    assert stats['length_mm'] == 12 and stats['tortuosity'] == 1
    assert main_path(line[1:2], np.eye(4))[1] is None
    rows = read_table('vessels.csv')
    samples = read_table('centerlines_ras.csv')
    assert len(rows) == 26
    for mod, count in [('CTA', 8), ('MRA', 10)]:
        file = ROOT/'annotations/TopCoW2024/cow_seg_labelsTr'/f'topcow_{mod[:2].lower()}_001.nii.gz'
        im = nib.load(file)
        data = np.asarray(im.dataobj)
        selected = [r for r in rows if r['modality'] == mod and r['annotated']=='1']
        assert len(selected) == count
        volume = np.count_nonzero(data) * np.prod(nib.affines.voxel_sizes(im.affine))
        assert np.isclose(sum(float(r['volume_mm3']) for r in selected), volume)
        for r in selected:
            pts = [p for p in samples if p['modality']==mod and p['vessel']==r['vessel']]
            xyz = np.array([[float(p[k+'_mm']) for k in 'xyz'] for p in pts])
            ijk = nib.affines.apply_affine(np.linalg.inv(im.affine), xyz)
            assert np.allclose(ijk, ijk.round(), atol=1e-4)
            assert (data[tuple(ijk.round().astype(int).T)] == int(r['label'])).all()
            length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
            assert abs(length-float(r['length_mm'])) < .001
            assert float(r['tortuosity']) >= 1
    print('001 passed', len(samples), 'points')


if __name__ == '__main__':
    check()
