"""Geometry, held-out independence and rejection tests; no photos or network."""
import unittest

import numpy as np

from ..lotmodel.camera import project
from .landmarks import neighborhood, register
from .template_fit import fit_instance
from .templates import geometry, stripes


class TemplatesTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='R',type='stall_row',color='yellow',settings=dict(start_ft=[0,0],heading_deg=6,
               stall_count=5,step_ft=9,stall_angle_deg=65,length_ft=18))
        self.H = np.array([[9,1,100],[.3,6,100],[.0002,.002,1]])

    def test_whole_row_and_photo_gate(self):
        g = geometry(self.row)
        self.assertEqual(len(g),6)
        starts = np.array([x['feet'][0] for x in g.values()])
        np.testing.assert_allclose(np.linalg.norm(np.diff(starts,axis=0),axis=1),9)
        anchors = [dict(feature=str(i),path=f'boundary:{i}',vertices=[0,1],
                        photo_px=project(self.H,g[f'boundary:{i}']['feet']+[1.,-.5]).tolist()) for i in (0,2,5)]
        local = {'median_ft':None}
        passed, paths = fit_instance(self.row,self.H,anchors,local)
        self.assertTrue(passed['drawn']); self.assertEqual(len(paths),6)
        rejected, _ = fit_instance(self.row,self.H,anchors[:1],local)
        self.assertFalse(rejected['drawn'])
        bad = dict(anchors[1],holdout=True,photo_px=(np.array(anchors[1]['photo_px'])+[0,22]).tolist())
        rejected,_ = fit_instance(self.row,self.H,anchors+[bad],local)
        self.assertFalse(rejected['drawn'])

    def test_stripes_and_composite_shapes(self):
        p = [[0,0],[8,0],[0,8]]
        seg = np.asarray(list(stripes(p,0,2)))
        np.testing.assert_allclose(seg[:,0,1],[2,4,6])
        np.testing.assert_allclose(seg[:,1].sum(axis=1),8)
        aisle = dict(outline_ft=p,stripe_angle_deg=0,stripe_spacing_ft=2)
        g = geometry(dict(id='ADA',type='ada_stall',color='blue',settings=dict(outline_ft=p,aisle=aisle,
                   symbol_ft=[[[1,1],[2,1]]])))
        self.assertEqual(set(g), {'stall','aisle','aisle:stripe:0','aisle:stripe:1','aisle:stripe:2','symbol:0'})
        self.assertTrue(geometry(dict(id='A',type='direction_arrow',color='white',settings=dict(
            heading_deg=90,length_ft=5,start_ft=[0,0],shape='turn')))['arrow']['fill'])

    def test_registration_folds(self):
        points = [[0,0],[30,0],[30,35],[0,35],[5,25],[24,12],[18,24],[4,5]]
        ties = [dict(group=str(i),holdout=i>=6,feet=q,photo_px=p.tolist())
                for i,(q,p) in enumerate(zip(points,project(self.H,points)))]
        rough = self.H.copy(); rough[0,2] += 11
        result = register(ties,rough)
        self.assertTrue(result['accepted'])
        self.assertLess(neighborhood(result,[15,15])['median_ft'],.001)
        self.assertIsNone(neighborhood(result,[400,400])['median_ft'])
        with self.assertRaises(ValueError): register(ties+[dict(ties[0],holdout=True)],rough)


if __name__=='__main__': unittest.main()
