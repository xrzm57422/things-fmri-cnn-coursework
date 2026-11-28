import numpy as np

def make_split(manifest, seed, categories_per_group=240, n_train=8, n_val=2, n_test=2):
    """A/B/C concept-disjoint, paired test, no fit of transformations on A for OOD."""
    rng = np.random.default_rng(seed)
    cats = np.array(sorted(manifest.concept.unique()))
    n = categories_per_group
    if len(cats) < 3*n:
        raise ValueError(f'Need at least {3*n} categories (A, B, independent PCA C); have {len(cats)}')
    cats = rng.permutation(cats)
    a, b, c = cats[:n], cats[n:2*n], cats[2*n:]
    result = {'seed':int(seed),'target_categories':a.tolist(),'source_categories':b.tolist(),
              'calibration_categories':c.tolist()}
    for prefix, group in [('id',a),('ood',b)]:
        train, val, test = [], [], []
        for cat in group:
            rows = manifest.index[manifest.concept == cat].to_numpy()
            if len(rows) != n_train+n_val+n_test:
                raise ValueError(f'{cat}: expected {n_train+n_val+n_test} unique images, got {len(rows)}')
            rows = rng.permutation(rows)
            train.extend(rows[:n_train]); val.extend(rows[n_train:n_train+n_val])
            test.extend(rows[n_train+n_val:])
        result[prefix+'_train'] = sorted(map(int,train))
        result[prefix+'_val'] = sorted(map(int,val))
        if prefix == 'id': result['test'] = sorted(map(int,test))
    result['calibration'] = manifest.index[manifest.concept.isin(c)].tolist()
    audit_split(manifest, result)
    # Session balance is recorded rather than corrected with test-derived parameters.
    if 'session' in manifest:
        result['reference_session_counts'] = {k: {str(a):int(b) for a,b in manifest.iloc[result[k]].session.value_counts().items()}
                                              for k in ['id_train','ood_train','id_val','ood_val','test']}
    return result

def audit_split(manifest, s):
    keys=['id_train','id_val','ood_train','ood_val','test','calibration']
    sets={k:set(s[k]) for k in keys}
    for i,k in enumerate(keys):
        if len(sets[k]) != len(s[k]): raise ValueError('Duplicate row in split')
        for j in keys[i+1:]:
            if sets[k] & sets[j]: raise ValueError(f'Image leakage: {k}, {j}')
    concept=lambda k:set(manifest.iloc[s[k]].concept)
    if concept('ood_train') & concept('test') or concept('ood_val') & concept('test'):
        raise ValueError('OOD category leakage')
    if concept('calibration') & (concept('id_train') | concept('ood_train')):
        raise ValueError('Calibration category leakage')
    if concept('id_train') != concept('test'): raise ValueError('ID category mismatch')
    if len(s['id_train']) != len(s['ood_train']): raise ValueError('Training budget mismatch')
