from pathlib import Path
import importlib.metadata
import os
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from .common import read_json,write_json,sha256,contract,lock,code_hash
from .splits import make_split,audit_split
from .ridge import fit_predict,correlations,score,paired_category_bootstrap

def test_pairing_null(y,pred,repeats,seed,max_dims=256):
    rng=np.random.default_rng(seed)
    dims=np.arange(y.shape[1])
    if len(dims)>max_dims: dims=np.sort(rng.choice(dims,max_dims,replace=False))
    yy=y[:,dims]; pp=pred[:,dims]
    null=[score(yy,pp[rng.permutation(len(pp))]) for _ in range(repeats)]
    return {'observed_subset_r':score(yy,pp),'null_median_r':float(np.median(null)),
            'null_95_interval':np.quantile(null,[.025,.975]).tolist(),
            'n_permutations':repeats,'dimensions':dims.tolist(),
            'scope':'conditional test-pairing shuffle; not a retrained-null or population-level significance test'}

def run(prepared,features,config,output):
    prepared=Path(prepared); features=Path(features); output=Path(output)
    cfg=read_json(config)
    manifest=pd.read_csv(prepared/'manifest.csv')
    if manifest.stimulus.duplicated().any(): raise ValueError('Duplicate manifest stimulus')
    required={'raw',f'pca{cfg["pca_dim"]}'}
    if not set(cfg['representations']).issubset(required): raise ValueError('Unknown representation')
    with lock(output), threadpool_limits(limits=cfg['cpu_threads']):
        fingerprints={'manifest':sha256(prepared/'manifest.csv')}
        for sub in cfg['subjects']:
            for name in ['brain.npy','voxel_ids.npy','main_metadata.csv']:
                p=prepared/f'sub-{sub}'/name
                fingerprints[f'{sub}/{name}']=sha256(p)
                expected=read_json(prepared/f'sub-{sub}'/'complete.json')['output_sha256'][name]
                if fingerprints[f'{sub}/{name}']!=expected: raise ValueError('Prepared data checksum mismatch')
        for model in cfg['models']:
            meta=read_json(features/model/'contract.json')
            if meta['manifest_sha256']!=fingerprints['manifest']: raise ValueError('Feature/image order mismatch')
            fingerprints[model]=sha256(features/model/'features.npy')
            if fingerprints[model]!=read_json(features/model/'complete.json')['sha256']: raise ValueError('Feature checksum mismatch')
            fingerprints[model+'_contract']=sha256(features/model/'contract.json')
        contract(output,{'config':cfg,'inputs':fingerprints,'code_sha256':code_hash(),
                         'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','scikit-learn']},
                         'metric':'median Pearson r across output dimensions; no noise correction'})
        for seed in cfg['seeds']:
            split=make_split(manifest,seed,cfg['categories_per_group'],cfg['train_per_category'],cfg['val_per_category'],cfg['test_per_category'])
            spath=output/'splits'/f'{seed}.json'
            if spath.exists() and read_json(spath)!=split: raise ValueError('Split changed')
            write_json(spath,split)
            test=split['test']; labels=manifest.iloc[test].concept.to_numpy()
            for model in cfg['models']:
                raw=np.load(features/model/'features.npy')
                if len(raw)!=len(manifest) or not np.isfinite(raw).all(): raise ValueError('Invalid feature matrix')
                for representation in cfg['representations']:
                    x=raw
                    if representation!='raw':
                        dim=cfg['pca_dim']
                        if dim>min(len(split['calibration'])-1,raw.shape[1]): raise ValueError('PCA dimension exceeds independent calibration sample rank')
                        pca=PCA(n_components=dim,svd_solver='randomized',random_state=seed,whiten=False)
                        pca.fit(raw[split['calibration']])
                        x=pca.transform(raw).astype('float32')
                        pdir=output/'pca'/f'{seed}_{model}'; pdir.mkdir(parents=True,exist_ok=True)
                        np.savez(pdir/'transform.npz',mean=pca.mean_,components=pca.components_,
                                 explained_variance_ratio=pca.explained_variance_ratio_)
                    for sub in cfg['subjects']:
                        y=np.load(prepared/f'sub-{sub}'/'brain.npy')
                        if len(y)!=len(manifest) or not np.isfinite(y).all(): raise ValueError('Invalid brain matrix')
                        submeta=pd.read_csv(prepared/f'sub-{sub}'/'main_metadata.csv')
                        if submeta.stimulus.tolist()!=manifest.stimulus.tolist(): raise ValueError('Brain/image alignment mismatch')
                        for direction,source,target in [('forward',x,y),('reverse',y,x)]:
                            dest=output/'cells'/f'{seed}_{model}_{representation}_sub-{sub}_{direction}'
                            done=dest/'metrics.json'
                            if done.exists():
                                m=read_json(done)
                                if sha256(dest/'predictions.npz')!=m['predictions_sha256']: raise ValueError('Corrupt result cell')
                                print(f'RESUME skip {dest.name}',flush=True); continue
                            dest.mkdir(parents=True,exist_ok=True)
                            predictions={}; details={}
                            for condition in ['id','ood']:
                                print(f'FIT {dest.name} {condition}',flush=True)
                                pred,detail=fit_predict(source,target,split[condition+'_train'],split[condition+'_val'],test,cfg['lambdas'])
                                predictions[condition]=pred
                                detail['test_median_r']=score(target[test],pred)
                                detail['valid_test_outputs']=int(np.isfinite(correlations(target[test],pred)).sum())
                                detail['test_pairing_null']=test_pairing_null(target[test],pred,cfg['null_permutations'],seed,max_dims=cfg['bootstrap_dimensions'])
                                details[condition]=detail
                            tmp=dest/'predictions.tmp.npz'
                            np.savez_compressed(tmp,id=predictions['id'],ood=predictions['ood'],
                                  truth=np.asarray(target[test],dtype='float32'),test_indices=np.array(test),
                                  id_r=correlations(target[test],predictions['id']),ood_r=correlations(target[test],predictions['ood']))
                            os.replace(tmp,dest/'predictions.npz')
                            boot=paired_category_bootstrap(target[test],predictions['id'],predictions['ood'],labels,
                                 cfg['bootstrap_repetitions'],seed,cfg['bootstrap_dimensions'])
                            session_counts={k:{str(a):int(b) for a,b in submeta.iloc[split[k]].session.value_counts().items()}
                                            for k in ['id_train','ood_train','id_val','ood_val','test']}
                            write_json(done,{'seed':seed,'model':model,'representation':representation,'subject':sub,
                                  'direction':direction,'feature_width':x.shape[1],'brain_width':y.shape[1],
                                  'test_n':len(test),'conditions':details,'category_bootstrap_subset':boot,
                                  'delta_ood_minus_id':details['ood']['test_median_r']-details['id']['test_median_r'],
                                  'session_counts':session_counts,'predictions_sha256':sha256(dest/'predictions.npz')})
                            print(f'DONE {dest.name}: ID={details["id"]["test_median_r"]:.4f}, OOD={details["ood"]["test_median_r"]:.4f}',flush=True)
        collect(output)
        expected=len(cfg['seeds'])*len(cfg['models'])*len(cfg['representations'])*len(cfg['subjects'])*2
        count=len(list((output/'cells').glob('*/metrics.json')))
        if count!=expected: raise RuntimeError(f'Incomplete result count: {count}/{expected}')
        write_json(output/'COMPLETE.json',{'cells':count,'condition_scores':count*2,'status':'complete'})

def collect(output):
    output=Path(output); rows=[]; deltas=[]
    for p in sorted((output/'cells').glob('*/metrics.json')):
        m=read_json(p)
        base={k:m[k] for k in ['seed','model','representation','subject','direction','test_n','feature_width','brain_width']}
        deltas.append({**base,'delta_ood_minus_id':m['delta_ood_minus_id']})
        for cond,d in m['conditions'].items():
            rows.append({**base,'condition':cond,'median_r':d['test_median_r'],'lambda':d['lambda'],
                         'valid_outputs':d['valid_test_outputs']})
    if not rows: raise ValueError('No completed cells yet')
    pd.DataFrame(rows).to_csv(output/'scores.csv',index=False)
    df=pd.DataFrame(deltas); df.to_csv(output/'paired_deltas.csv',index=False)
    # Split variation is descriptive, never treated as independent participants.
    grouped=df.groupby(['subject','model','representation','direction']).delta_ood_minus_id
    grouped.agg(['mean','median','min','max','count']).reset_index().to_csv(output/'per_subject_summary.csv',index=False)
    return pd.DataFrame(rows)

def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output); data=collect(output)
    for representation,part in data.groupby('representation'):
        subjects=sorted(part.subject.unique()); fig,axes=plt.subplots(2,len(subjects),figsize=(4*len(subjects),7),squeeze=False,sharey=True)
        for row,direction in enumerate(['forward','reverse']):
            for col,sub in enumerate(subjects):
                ax=axes[row,col]
                for model,color in [('resnet18','#0072B2'),('resnet50','#D55E00')]:
                    a=part[(part.subject==sub)&(part.direction==direction)&(part.model==model)]
                    if a.empty: continue
                    pivot=a.pivot(index='seed',columns='condition',values='median_r')
                    for _,r in pivot.iterrows(): ax.plot([0,1],[r['id'],r['ood']],color=color,alpha=.18,linewidth=.8)
                    ax.plot([0,1],pivot[['id','ood']].mean().to_numpy(),'-o',color=color,label=model)
                ax.axhline(0,color='.7',linewidth=.8)
                ax.set_xticks([0,1],['Within-category','Held-out category'])
                ax.set_title(f'Subject {sub} / {direction}'); ax.set_ylabel('Median test Pearson r')
                ax.legend(frameon=False)
        fig.suptitle(f'{representation}: thin lines = split variation; no population inference')
        fig.tight_layout(); fig.savefig(output/f'prediction_{representation}.png',dpi=180); fig.savefig(output/f'prediction_{representation}.pdf'); plt.close(fig)
    print(f'Tables and figures saved to {output}',flush=True)
