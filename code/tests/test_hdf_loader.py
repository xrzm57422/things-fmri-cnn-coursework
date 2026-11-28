"""Synthetic HDF fixtures: no real experimental images or neural records."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from brainalign.data import prepare

class HDFTests(unittest.TestCase):
    def test_voxel_and_trial_labels_not_positions(self):
        try: import tables
        except ImportError: self.skipTest('PyTables unavailable')
        rng=np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);raw=root/'raw';raw.mkdir()
            rows=[]
            for session in range(1,13):
                for c in range(720):
                    rows.append(dict(trial_type='train',session=session,run=1,subject_id=1,trial_id=len(rows),
                                     stimulus=f'cat{c}_{session}.jpg',concept=f'cat{c}'))
                for c in range(100):
                    rows.append(dict(trial_type='test',session=session,run=1,subject_id=1,trial_id=len(rows),
                                     stimulus=f'repeat{c}.jpg',concept=f'cat{c}'))
            stim=pd.DataFrame(rows);stim.to_csv(raw/'sub-01_StimulusMetadata.csv',index=False)
            vox=pd.DataFrame({'voxel_id':[40,20,80,10,90],'lLOC':[1,0,1,0,0],'rLOC':[0,1,0,0,0]})
            vox.to_csv(raw/'sub-01_VoxelMetadata.csv',index=False)
            ids=np.array([90,80,10,40,20])
            matrix=rng.normal(size=(len(ids),len(stim))).astype('float32')
            response=pd.DataFrame(matrix,columns=stim.trial_id.tolist());response['voxel_id']=ids
            columns=list(response.columns);rng.shuffle(columns)
            response=response[columns]
            response.to_hdf(raw/'sub-01_ResponseData.h5',key='responses',format='fixed')
            dummy=root/'image.jpg';dummy.write_bytes(b'synthetic-placeholder-no-image-inference')
            paths={name:dummy for name in stim.loc[stim.trial_type=='train','stimulus']}
            with patch('brainalign.data.image_index',return_value=paths):
                prepare(raw,root,root/'prepared',['01'],block_rows=2)
            main=stim[stim.trial_type=='train'].sort_values('stimulus')
            expected=matrix[[3,4,1]][:,main.trial_id].T
            actual=np.load(root/'prepared/sub-01/brain.npy')
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(actual.shape,(8640,3))

if __name__=='__main__':unittest.main()
