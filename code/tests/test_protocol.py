import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import io
import hashlib
import zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from brainalign.common import write_json,sha256,save_npy
from brainalign.splits import make_split,audit_split
from brainalign.ridge import RidgePath,fit_predict,correlations,paired_category_bootstrap

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(7)
        self.manifest=pd.DataFrame([{'stimulus':f'c{c}_{i}.jpg','concept':f'c{c}','session':i+1}
                                    for c in range(9) for i in range(12)])

    def test_paired_splits_and_calibration_are_disjoint(self):
        s=make_split(self.manifest,77,3)
        audit_split(self.manifest,s)
        self.assertEqual(s,make_split(self.manifest,77,3))
        self.assertEqual(len(s['id_train']),24)
        self.assertEqual(len(s['test']),6)
        bad=dict(s);bad['ood_train']=s['ood_train'][:-1]+s['test'][:1]
        with self.assertRaises(ValueError): audit_split(self.manifest,bad)

    def test_ridge_matches_independent_sklearn_solution(self):
        x=self.rng.normal(size=(50,13)); y=self.rng.normal(size=(50,7)); q=self.rng.normal(size=(11,13))
        path=RidgePath(x,y); lam=.003
        ref=Ridge(alpha=50*lam*13).fit((x-path.mean)/path.sd,y)
        actual=path.predict_projected(path.project(q),lam)
        np.testing.assert_allclose(actual,ref.predict((q-path.mean)/path.sd),rtol=1e-7,atol=1e-7)

    def test_test_targets_do_not_affect_model_selection_or_predictions(self):
        x=self.rng.normal(size=(70,8));y=x@self.rng.normal(size=(8,6))
        tr=list(range(40));va=list(range(40,55));te=list(range(55,70))
        p,a=fit_predict(x,y,tr,va,te,[.0001,.01,1])
        changed=y.copy();changed[te]=10000*self.rng.normal(size=(15,6))
        q,b=fit_predict(x,changed,tr,va,te,[.0001,.01,1])
        np.testing.assert_array_equal(p,q);self.assertEqual(a,b)

    def test_metric_handles_constant_predictions_and_negative_correlations(self):
        y=np.arange(10.)[:,None]
        self.assertAlmostEqual(correlations(y,-y)[0],-1)
        self.assertEqual(correlations(y,np.ones_like(y))[0],0)
        self.assertTrue(np.isnan(correlations(np.ones_like(y),y)[0]))

    def test_category_bootstrap_is_paired(self):
        y=self.rng.normal(size=(12,6)); labels=np.repeat(np.arange(6),2)
        b=paired_category_bootstrap(y,y,y,labels,20,2,4)
        self.assertEqual(b['ci95'],[0.,0.])

    def test_archive_path_traversal_is_rejected(self):
        from brainalign.downloads import safe_extract
        with tempfile.TemporaryDirectory() as t:
            z=Path(t)/'bad.zip'
            with zipfile.ZipFile(z,'w') as a:a.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(z,Path(t)/'out')

    def test_download_resume_and_integrity(self):
        from brainalign.downloads import download
        class Response(io.BytesIO):
            status=206
            headers={'Content-Length':'3','Content-Range':'bytes 3-5/6'}
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'file.bin';dest.with_name('file.bin.part').write_bytes(b'abc')
            with patch('urllib.request.urlopen',return_value=Response(b'def')) as call:
                download('https://example.test/file',dest,size=6,md5=hashlib.md5(b'abcdef').hexdigest())
                self.assertEqual(call.call_args.args[0].get_header('Range'),'bytes=3-')
            self.assertEqual(dest.read_bytes(),b'abcdef')
            dest.write_bytes(b'xxxxxx')
            with self.assertRaises(ValueError): download('https://example.test/file',dest,size=6,md5=hashlib.md5(b'abcdef').hexdigest())

    def test_image_download_selects_original_archive_and_instructions(self):
        from brainalign.downloads import images
        with tempfile.TemporaryDirectory() as t, patch('brainalign.downloads.download') as fetch:
            images(Path(t))
            names=[c.args[1].name for c in fetch.call_args_list]
            self.assertEqual(names,['images_THINGS.zip','password_images.txt','LICENSE'])
            self.assertTrue(all(c.kwargs['md5'] for c in fetch.call_args_list))

    def test_full_synthetic_experiment_resume_and_config_guard(self):
        from brainalign.experiment import run,plot
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);prep=root/'prepared';feat=root/'features';prep.mkdir()
            m=self.manifest;m.to_csv(prep/'manifest.csv',index=False)
            latent=self.rng.normal(size=(len(m),5))
            brain=(latent@self.rng.normal(size=(5,10))+.05*self.rng.normal(size=(len(m),10))).astype('float32')
            sub=prep/'sub-01';sub.mkdir()
            save_npy(sub/'brain.npy',brain);save_npy(sub/'voxel_ids.npy',np.arange(10))
            m.to_csv(sub/'main_metadata.csv',index=False)
            write_json(sub/'complete.json',{'output_sha256':{n:sha256(sub/n) for n in ['brain.npy','voxel_ids.npy','main_metadata.csv']}})
            for model,dim in [('resnet18',12),('resnet50',16)]:
                d=feat/model;d.mkdir(parents=True)
                save_npy(d/'features.npy',(latent@self.rng.normal(size=(5,dim))).astype('float32'))
                write_json(d/'contract.json',{'manifest_sha256':sha256(prep/'manifest.csv')})
                write_json(d/'complete.json',{'sha256':sha256(d/'features.npy')})
            cfg={'subjects':['01'],'models':['resnet18','resnet50'],'representations':['raw','pca4'],
                 'seeds':[5],'categories_per_group':3,'train_per_category':8,'val_per_category':2,'test_per_category':2,
                 'lambdas':[.00001,.01],'pca_dim':4,'null_permutations':5,'bootstrap_repetitions':5,
                 'bootstrap_dimensions':4,'cpu_threads':1}
            path=root/'config.json';write_json(path,cfg)
            run(prep,feat,path,root/'results');plot(root/'results')
            self.assertEqual(json.loads((root/'results/COMPLETE.json').read_text())['condition_scores'],16)
            scores=pd.read_csv(root/'results/scores.csv')
            self.assertTrue((scores.median_r>.5).all())
            run(prep,feat,path,root/'results')
            cfg['lambdas']=[1];write_json(path,cfg)
            with self.assertRaises(RuntimeError):run(prep,feat,path,root/'results')

if __name__=='__main__':unittest.main()
