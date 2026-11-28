from pathlib import Path
import numpy as np
import pandas as pd
from .common import sha256,contract,write_json,read_json,save_npy,lock

WEIGHTS={
 'resnet18':('resnet18-f37072fd.pth','https://download.pytorch.org/models/resnet18-f37072fd.pth',512),
 'resnet50':('resnet50-0676ba61.pth','https://download.pytorch.org/models/resnet50-0676ba61.pth',2048)
}

def extract(prepared, weights, output, models, device='cuda:0', batch_size=64):
    import torch
    import torchvision
    from torchvision import models as tvm, transforms
    from PIL import Image
    prepared=Path(prepared); weights=Path(weights); output=Path(output)
    manifest=pd.read_csv(prepared/'manifest.csv')
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; fix environment or explicitly choose --device cpu')
    torch.manual_seed(20261126)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # Preserve the complete square THINGS stimulus: intentionally not ImageNet center crop.
    transform=transforms.Compose([transforms.Resize((224,224),interpolation=transforms.InterpolationMode.BILINEAR,antialias=True),
        transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    for name in models:
        filename,_,width=WEIGHTS[name]; p=weights/filename
        digest=sha256(p)
        if not digest.startswith(filename.split('-')[1].split('.')[0]): raise ValueError(f'Weight checksum mismatch: {p}')
        dest=output/name
        spec={'manifest_sha256':sha256(prepared/'manifest.csv'),'weights_sha256':digest,'weights':'IMAGENET1K_V1',
              'layer':'avgpool then flatten; fc removed','preprocess':'RGB full-image resize 224x224 bilinear antialias; ImageNet mean/std',
              'torch':torch.__version__,'torchvision':torchvision.__version__,'dtype':'float32','dimension':width}
        with lock(dest):
            contract(dest,spec)
            if (dest/'complete.json').exists():
                if sha256(dest/'features.npy')!=read_json(dest/'complete.json')['sha256']: raise ValueError('Corrupt feature cache')
                print(f'FEATURES cached {name}',flush=True); continue
            # Always load explicit local weights; feature extraction never accesses network.
            model=getattr(tvm,name)(weights=None)
            state=torch.load(p,map_location='cpu',weights_only=True)
            model.load_state_dict(state,strict=True); model.fc=torch.nn.Identity()
            model.eval().requires_grad_(False).to(device)
            values=np.empty((len(manifest),width),dtype='float32')
            with torch.inference_mode():
                for start in range(0,len(manifest),batch_size):
                    batch=[]
                    for row in manifest.iloc[start:start+batch_size].itertuples():
                        if sha256(row.path)!=row.sha256: raise ValueError(f'Image content changed: {row.path}')
                        with Image.open(row.path) as im: batch.append(transform(im.convert('RGB')))
                    result=model(torch.stack(batch).to(device)).cpu().numpy()
                    values[start:start+len(batch)]=result
                    if start%(batch_size*20)==0: print(f'{name}: {start+len(batch)}/{len(manifest)}',flush=True)
            if not np.isfinite(values).all(): raise ValueError('Nonfinite CNN features')
            save_npy(dest/'features.npy',values)
            write_json(dest/'complete.json',{'sha256':sha256(dest/'features.npy'),'n_images':len(manifest),'width':width})
            del model
            if device.startswith('cuda'): torch.cuda.empty_cache()
