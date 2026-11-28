from pathlib import Path
import os
import numpy as np
import pandas as pd
from .common import contract, write_json, read_json, sha256, save_npy, lock
from .ridge import correlations

REQUIRED_STIM = ['trial_type','session','run','subject_id','trial_id','stimulus','concept']

def metadata(raw, subject):
    raw=Path(raw)
    s=pd.read_csv(raw/f'sub-{subject}_StimulusMetadata.csv')
    if not set(REQUIRED_STIM).issubset(s): raise ValueError(f'Unexpected stimulus columns: {s.columns.tolist()}')
    if s.trial_id.duplicated().any(): raise ValueError('Duplicate trial_id')
    if set(s.trial_type) != {'train','test'}: raise ValueError('Unexpected trial_type; inspect original release')
    main=s[s.trial_type=='train'].copy()
    if main.stimulus.duplicated().any(): raise ValueError('Repeated image in original train set')
    if set(main.groupby('concept').size()) != {12}: raise ValueError('Expected exactly 12 main images per concept')
    if main.concept.nunique()!=720 or len(main)!=8640: raise ValueError('Expected THINGS-fMRI 720 concepts / 8640 main images')
    return s,main

def image_index(root, required):
    required=set(required); found={}
    for p in Path(root).rglob('*'):
        if p.is_file() and p.name in required:
            if p.name in found: raise ValueError(f'Duplicate image filename: {p.name}; choose the ORIGINAL image directory only')
            found[p.name]=p.resolve()
    missing=required-set(found)
    if missing: raise FileNotFoundError(f'{len(missing)} exact stimulus images missing; examples: {sorted(missing)[:10]}. THINGSplus CC0 substitutes cannot be used.')
    return found

def inspect(raw, subjects):
    for sub in subjects:
        s,m=metadata(raw,sub)
        v=pd.read_csv(Path(raw)/f'sub-{sub}_VoxelMetadata.csv',nrows=4)
        p=Path(raw)/f'sub-{sub}_ResponseData.h5'
        with pd.HDFStore(p,'r') as store:
            keys=store.keys()
            if len(keys)!=1: raise ValueError(f'Expected one response table: {keys}')
            frame=store.select(keys[0],start=0,stop=2)
            print(f'sub-{sub}: images={len(m)}, categories={m.concept.nunique()}, HDF key={keys[0]}, first block={frame.shape}',flush=True)
            print('HDF columns first/last:',list(frame.columns[:3]),list(frame.columns[-3:]))
        print('ROI columns:',[c for c in ['lLOC','rLOC','V1','V2','V3','IT'] if c in v])
        print('Stimulus columns:',s.columns.tolist())

def prepare(raw, images, out, subjects, roi_columns=('lLOC','rLOC'), block_rows=256):
    raw=Path(raw); out=Path(out)
    with lock(out):
        canonical=None
        for sub in subjects:
            s,m=metadata(raw,sub)
            m=m.sort_values('stimulus').reset_index(drop=True)
            if canonical is None:
                canonical=m[['stimulus','concept']].copy()
                paths=image_index(images,canonical.stimulus)
                manifest=m[['stimulus','concept','session','run']].copy()
                manifest['path']=[str(paths[x]) for x in manifest.stimulus]
                manifest['sha256']=[sha256(paths[x]) for x in manifest.stimulus]
                target=out/'manifest.csv'
                if target.exists():
                    old=pd.read_csv(target)
                    if not old.equals(manifest): raise ValueError('Prepared manifest differs; choose a new work directory')
                else: manifest.to_csv(target,index=False)
            elif not canonical.equals(m[['stimulus','concept']]):
                raise ValueError('Participants do not share the identical main image/category set')
            paths_in=[raw/f'sub-{sub}_{suffix}' for suffix in ['StimulusMetadata.csv','VoxelMetadata.csv','ResponseData.h5']]
            spec={'source_files':[{ 'name':p.name,'bytes':p.stat().st_size,
                     'sha256':sha256(p) if p.suffix=='.csv' else None} for p in paths_in],
                  'manifest_sha256':sha256(out/'manifest.csv'),'roi_columns':list(roi_columns),
                  'schema':'official pandas table v2; voxel_id and trial_id matching; main train only'}
            dest=out/f'sub-{sub}'; dest.mkdir(exist_ok=True)
            contract(dest,spec)
            if (dest/'complete.json').exists():
                saved=read_json(dest/'complete.json')
                for name,h in saved['output_sha256'].items():
                    if sha256(dest/name)!=h: raise ValueError(f'Corrupt prepared output: {dest/name}')
                print(f'Prepared sub-{sub} already complete',flush=True); continue
            v=pd.read_csv(paths_in[1],usecols=['voxel_id',*roi_columns])
            if v.voxel_id.duplicated().any(): raise ValueError('Duplicate voxel_id')
            for col in roi_columns:
                if not set(v[col].dropna().unique()).issubset({0,1,False,True}):
                    raise ValueError(f'ROI {col} is not binary; inspect before proceeding')
            selected=v.loc[v[list(roi_columns)].fillna(0).astype(bool).any(axis=1),'voxel_id'].to_numpy()
            if not len(selected): raise ValueError('Selected ROI is empty')
            id_to_col={x:i for i,x in enumerate(selected)}
            y=np.empty((len(s),len(selected)),dtype='float32'); seen=set()
            response_file=paths_in[2]
            with pd.HDFStore(response_file,'r') as store:
                keys=store.keys()
                if len(keys)!=1: raise ValueError('Ambiguous HDF table')
                for start in range(0,len(v),block_rows):
                    frame=store.select(keys[0],start=start,stop=start+block_rows)
                    if 'voxel_id' not in frame: raise ValueError('Response table missing voxel_id')
                    keep=frame.voxel_id.isin(id_to_col)
                    if keep.any():
                        frame=frame.loc[keep]
                        ids=frame.voxel_id.to_numpy()
                        if seen.intersection(ids): raise ValueError('Duplicate response voxel')
                        seen.update(ids)
                        values=frame.drop(columns='voxel_id')
                        # Explicit trial labels, never silently assume table column order.
                        values.columns=pd.to_numeric(values.columns,errors='raise').astype(int)
                        if values.columns.duplicated().any() or set(values.columns)!=set(s.trial_id):
                            raise ValueError('HDF trial columns do not match stimulus trial_id')
                        y[:,[id_to_col[i] for i in ids]]=values.loc[:,s.trial_id.tolist()].to_numpy(dtype='float32').T
                    if start%(block_rows*100)==0: print(f'sub-{sub}: read {start}/{len(v)} voxels; ROI matched {len(seen)}/{len(selected)}',flush=True)
            if len(seen)!=len(selected): raise ValueError('Not all selected voxel IDs found in HDF')
            if not np.isfinite(y).all(): raise ValueError('Nonfinite brain responses; investigate before analysis')
            row_by_trial={x:i for i,x in enumerate(s.trial_id)}
            main_rows=[row_by_trial[x] for x in m.trial_id]
            repeat_mask=s.trial_type=='test'
            save_npy(dest/'brain.npy',y[main_rows])
            save_npy(dest/'repeat_brain.npy',y[repeat_mask])
            save_npy(dest/'voxel_ids.npy',selected.astype('int64'))
            s.loc[repeat_mask].to_csv(dest/'repeat_metadata.csv',index=False)
            m.to_csv(dest/'main_metadata.csv',index=False)
            names=['brain.npy','repeat_brain.npy','voxel_ids.npy','repeat_metadata.csv','main_metadata.csv']
            write_json(dest/'complete.json',{'subject':sub,'n_main':len(m),'n_voxels':len(selected),
                                           'output_sha256':{n:sha256(dest/n) for n in names}})
            print(f'PREPARED sub-{sub}: {len(m)} images x {len(selected)} LOC voxels',flush=True)

def reliability(prepared, subjects):
    """Independent repeated-image diagnostic, never a correction of main scores."""
    prepared=Path(prepared)
    for sub in subjects:
        d=prepared/f'sub-{sub}'
        s=pd.read_csv(d/'repeat_metadata.csv'); y=np.load(d/'repeat_brain.npy')
        a=[]; b=[]
        for _,g in s.groupby('stimulus',sort=True):
            arows=g.index[g.session%2==1]; brows=g.index[g.session%2==0]
            if len(arows)<2 or len(brows)<2: raise ValueError('Insufficient independent repeat halves')
            a.append(y[arows].mean(0)); b.append(y[brows].mean(0))
        r=correlations(np.array(a),np.array(b))
        save_npy(d/'repeat_split_half_r.npy',r)
        write_json(d/'reliability.json',{'n_images':len(a),'median_raw_split_half_r':float(np.nanmedian(r)),
                   'split':'odd vs even acquisition sessions',
                   'use':'diagnostic only; NOT a noise ceiling applied to the main single-presentation category test'})
