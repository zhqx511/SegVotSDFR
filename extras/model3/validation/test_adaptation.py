"""Engineering tests. No clinical performance claims."""
import sys,tempfile,unittest,struct
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from image_io import Volume,load,write,check_grid
from config import Config
from preprocessing import preprocess,graph_scales
from refine import labels,run_arrays
from legacy_support import graphcut
from dual import edge_model,cut,energy,faces

class TestAdaptation(unittest.TestCase):
    def setUp(self):
        self.sp=np.array([1.,1.2,2.]);self.aff=np.diag([*self.sp,1.]);self.arr=np.arange(4*5*6,dtype=np.float32).reshape(4,5,6)-60;self.ref=Volume(self.arr,self.aff,self.sp,{})
    def test_scaled_nifti(self):
        with tempfile.TemporaryDirectory() as d:
            for s,b in [(1.,0.),(.5,-1024.),(2.,-1024.),(-2.,10.)]:
                p=Path(d)/'x.nii.gz';write(p,(self.arr-b)/s,self.ref,dtype='f4',slope=s,intercept=b);v=load(p,backend='native');np.testing.assert_array_equal(v.array,self.arr);check_grid(v,self.ref)
    def test_slope_zero(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.nii';write(p,self.arr,self.ref,dtype='f4',slope=0.,intercept=500.);np.testing.assert_array_equal(load(p,backend='native').array,self.arr)
    def test_grid_rejection(self):
        aff=self.aff.copy();aff[0,3]=2
        with self.assertRaises(ValueError):check_grid(self.ref,Volume(self.arr,aff,self.sp,{}))
    def test_labels(self):
        np.testing.assert_array_equal(labels(np.array([0,1,2,205]),[1,2]),[0,1,1,0]);np.testing.assert_array_equal(labels(np.array([0,1,2,205]),[205]),[0,0,0,1])
        with self.assertRaises(ValueError):labels(np.array([0,2]),None)
    def test_normalization_affine_intensity(self):
        I=np.arange(1000,dtype='f4').reshape(10,10,10)+1;m=np.zeros(I.shape,bool);m[3:7,3:7,3:7]=1;c=Config(modality='MRI',normalization='robust',graph_sigma_mode='adaptive');a,_=preprocess(I,m,np.ones(3),c);b,_=preprocess(2*I+11,m,np.ones(3),c);np.testing.assert_allclose(a,b,atol=2e-6);sigma=graph_scales(a,m,m,np.ones(3),c);self.assertTrue(np.all(sigma>0))
    def test_identical_mask(self):
        I=np.zeros((12,14,10),'f4');m=np.zeros(I.shape,bool);m[3:9,3:10,2:8]=1;c=Config(spatial_mode='auto',save_fields=True);out,crop,fields,d=run_arrays(I,[m,m,m],np.array([3.,1.,1.]),c);self.assertEqual(d['selected'],'ge2_identical_masks');self.assertEqual(d['axis_permutation'],[1,2,0]);np.testing.assert_array_equal(out['refined'],m[crop]);self.assertTrue(np.array_equal(fields['field']<=0,out['refined']))
    def test_non_nested_rejected(self):
        I=np.zeros((8,8,8),'f4');m=np.zeros(I.shape,bool);m[2:6,2:6,2:6]=1;m3=np.roll(m,1,axis=0)
        with self.assertRaisesRegex(ValueError,'Nested'):run_arrays(I,[m,m,m3],np.ones(3),Config())
    def test_insufficient_region(self):
        I=np.arange(12**3,dtype='f4').reshape(12,12,12);m=np.zeros(I.shape,bool);m[5,5,5]=1;m1=m.copy();m1[6,5,5]=1;out,_,_,d=run_arrays(I,[m1,m,m],np.ones(3),Config());self.assertEqual(d['selected'],'ge2_insufficient_region');self.assertEqual(d['changes_vs_ge2'],0)
    def test_edge_fallback(self):
        I=np.zeros((8,8,8),'f4');core=np.zeros_like(I,bool);core[3:5,3:5,3:5]=1;outer=np.zeros_like(core);outer[2:6,2:6,2:6]=1;E,d=edge_model(I,np.ones(3),core,~outer,outer&~core,np.zeros_like(core),relative=True,axes=(0,1,2));self.assertFalse(d['enabled'])
    def test_graph_energy(self):
        I=np.arange(8,dtype='f4').reshape(2,2,2);sp=np.ones(3);L=np.array([-.6,.5,1.,-.2,.1,-1.1,.4,.7]).reshape(I.shape);free=np.ones(I.shape,bool);base=np.zeros(I.shape,bool);E=[(np.full(I[a].shape,.4,'f4'),np.full(I[a].shape,-.6,'f4')) for a,b in map(faces,range(3))];sigma=(1.,2.,3.);out=cut(L,free,base,I,sp,E,1.5,sigma=sigma);v=energy(out,L,free,I,sp,E,1.5,sigma=sigma);best=min(energy(np.array([(j>>i)&1 for i in range(8)],bool).reshape(I.shape),L,free,I,sp,E,1.5,sigma=sigma) for j in range(256));self.assertLessEqual(v,best+.015)
    def test_memory_guard(self):
        I=np.zeros((16,16,16),'f4');m=np.zeros(I.shape,bool);m[4:12,4:12,4:12]=1
        with self.assertRaises(MemoryError):run_arrays(I,[m,m,m],np.ones(3),Config(max_crop_voxels=100))
if __name__=='__main__':unittest.main(verbosity=2)
