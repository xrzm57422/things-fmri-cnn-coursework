import numpy as np
from scipy.linalg import eigh

def correlations(y, pred):
    """Pearson per output; zero-variance predictions score 0, constant targets NaN."""
    y = np.asarray(y, dtype=np.float64); pred = np.asarray(pred, dtype=np.float64)
    y = y-y.mean(0); pred = pred-pred.mean(0)
    a = np.sum(y*y,0); b = np.sum(pred*pred,0)
    r = np.divide(np.sum(y*pred,0), np.sqrt(a*b), out=np.zeros_like(a), where=(a*b)>1e-20)
    r[a <= 1e-20] = np.nan
    return np.clip(r,-1,1)

def score(y, pred):
    r=correlations(y,pred)
    if not np.isfinite(r).any(): raise ValueError('All target dimensions are constant')
    return float(np.nanmedian(r))

def standardize_fit(x):
    x=np.asarray(x,dtype=np.float64)
    mean=x.mean(0); sd=x.std(0)
    sd=np.where(sd>1e-12,sd,1.0)
    return mean,sd

class RidgePath:
    """One dual eigendecomposition for an entire lambda grid; train-only scaling.

    Objective: mean squared error + lambda*||W||^2.
    Kernel scaled by input width, making lambda grids less dimension-dependent.
    Targets centered only; correlation is affine invariant per output.
    """
    def __init__(self, x, y):
        self.mean,self.sd=standardize_fit(x)
        self.x=(np.asarray(x,dtype=np.float64)-self.mean)/self.sd
        self.ym=np.asarray(y,dtype=np.float64).mean(0)
        self.n,self.p=self.x.shape
        kernel=(self.x@self.x.T)/self.p
        self.d,self.u=eigh(kernel,check_finite=True)
        self.d=np.maximum(self.d,0)
        self.uy=self.u.T@(np.asarray(y,dtype=np.float64)-self.ym)

    def project(self,x):
        z=(np.asarray(x,dtype=np.float64)-self.mean)/self.sd
        return ((z@self.x.T)/self.p)@self.u

    def predict_projected(self, z, lam):
        return (z/(self.d+self.n*lam))@self.uy+self.ym

def fit_predict(x, y, train, val, test, lambdas):
    if any(float(l)<=0 for l in lambdas): raise ValueError('Ridge lambda must be positive')
    path=RidgePath(x[train],y[train])
    projected=path.project(x[val])
    scores=[score(y[val],path.predict_projected(projected,l)) for l in lambdas]
    best=int(np.argmax(scores))
    pred=path.predict_projected(path.project(x[test]),lambdas[best])
    return pred.astype('float32'), {'lambda':float(lambdas[best]),'validation_scores':scores,
                                   'selected_on':'validation_only','training_n':len(train)}

def paired_category_bootstrap(y, id_pred, ood_pred, labels, n_boot, seed, dimensions=256):
    """Conditional test-category uncertainty; not participant/population inference.

    Uses one fixed label-blind dimension subset for tractability; point/CI use
    exactly the same subset. Full-dimension primary scores are separate.
    """
    rng=np.random.default_rng(seed)
    dims=np.arange(y.shape[1])
    if len(dims)>dimensions: dims=np.sort(rng.choice(dims,dimensions,replace=False))
    y=y[:,dims]; p=id_pred[:,dims]; q=ood_pred[:,dims]
    cats=np.unique(labels); groups=[np.flatnonzero(labels==c) for c in cats]
    observed=score(y,q)-score(y,p)
    values=[]
    for _ in range(n_boot):
        rows=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))])
        values.append(score(y[rows],q[rows])-score(y[rows],p[rows]))
    return {'delta_ood_minus_id':observed,'ci95':np.quantile(values,[.025,.975]).tolist(),
            'n_boot':n_boot,'dimensions':dims.tolist(),
            'scope':'conditional on fitted mappings, one participant and split; fixed dimension subset'}
