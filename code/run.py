#!/usr/bin/env python3
"""Run this entry point on Linux. Use --help for all stages."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from brainalign.common import ROOT,write_json

def main():
    parser=argparse.ArgumentParser(description='THINGS-fMRI CNN bidirectional category generalization')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('check-env')
    p=sub.add_parser('download-fmri'); p.add_argument('--subjects',nargs='+',default=['01','02','03']); p.add_argument('--data',type=Path,default=ROOT/'data')
    p=sub.add_parser('download-images'); p.add_argument('--data',type=Path,default=ROOT/'data')
    p=sub.add_parser('unpack-images'); p.add_argument('--password',default=os.environ.get('THINGS_ZIP_PASSWORD')); p.add_argument('--data',type=Path,default=ROOT/'data')
    p=sub.add_parser('download-weights'); p.add_argument('--weights',type=Path,default=ROOT/'weights')
    p=sub.add_parser('download-file'); p.add_argument('--url',required=True); p.add_argument('--target',type=Path,required=True)
    for cmd in ['inspect','prepare']:
        p=sub.add_parser(cmd); p.add_argument('--raw',type=Path,default=ROOT/'data/raw/betas_csv')
        p.add_argument('--subjects',nargs='+',default=['01','02','03'])
        if cmd=='prepare':
            p.add_argument('--images',type=Path,default=ROOT/'data/images'); p.add_argument('--out',type=Path,default=ROOT/'work/prepared')
            p.add_argument('--roi-columns',nargs='+',default=['lLOC','rLOC']); p.add_argument('--block-rows',type=int,default=256)
    p=sub.add_parser('features'); p.add_argument('--prepared',type=Path,default=ROOT/'work/prepared')
    p.add_argument('--weights',type=Path,default=ROOT/'weights'); p.add_argument('--out',type=Path,default=ROOT/'work/features')
    p.add_argument('--models',nargs='+',choices=['resnet18','resnet50'],default=['resnet18','resnet50'])
    p.add_argument('--device',default='cuda:0'); p.add_argument('--batch-size',type=int,default=64)
    p=sub.add_parser('reliability'); p.add_argument('--prepared',type=Path,default=ROOT/'work/prepared'); p.add_argument('--subjects',nargs='+',default=['01','02','03'])
    p=sub.add_parser('run'); p.add_argument('--prepared',type=Path,default=ROOT/'work/prepared'); p.add_argument('--features',type=Path,default=ROOT/'work/features')
    p.add_argument('--config',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    for cmd in ['plot','collect']:
        p=sub.add_parser(cmd); p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); cmd=args.command
    if cmd=='check-env':
        import importlib.metadata
        report={'host':platform.node(),'platform':platform.platform(),'python':sys.version,'executable':sys.executable,
                'free_disk_GiB':round(shutil.disk_usage(ROOT).free/1024**3,2),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES','unset')}
        report['packages']={}
        for name in ['numpy','pandas','scipy','scikit-learn','tables','h5py','torch','torchvision','Pillow','matplotlib']:
            try: report['packages'][name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: report['packages'][name]='MISSING'
        try:
            import torch,torchvision,tables,h5py
            report['cuda_available']=torch.cuda.is_available(); report['torch_cuda']=torch.version.cuda
            report['gpus']=[{'name':torch.cuda.get_device_name(i),'VRAM_GiB':round(torch.cuda.get_device_properties(i).total_memory/1024**3,1)} for i in range(torch.cuda.device_count())]
            report['imports_ok']=True
        except Exception as e: report['imports_ok']=False; report['import_error']=str(e)
        print(json.dumps(report,indent=2,ensure_ascii=False)); write_json(ROOT/'logs/environment.json',report)
        if not report['imports_ok']: raise SystemExit('Environment imports failed; fix before running experiments')
    elif cmd.startswith('download-') or cmd=='unpack-images':
        from brainalign import downloads as d
        if cmd=='download-fmri': d.fmri(args.data,args.subjects)
        elif cmd=='download-images': d.images(args.data)
        elif cmd=='unpack-images': d.unpack_images(args.data,args.password)
        elif cmd=='download-weights': d.model_weights(args.weights)
        else: d.download(args.url,args.target)
    elif cmd in ['inspect','prepare','reliability']:
        from brainalign import data as d
        if cmd=='inspect': d.inspect(args.raw,args.subjects)
        elif cmd=='prepare': d.prepare(args.raw,args.images,args.out,args.subjects,args.roi_columns,args.block_rows)
        else: d.reliability(args.prepared,args.subjects)
    elif cmd=='features':
        from brainalign.features import extract
        extract(args.prepared,args.weights,args.out,args.models,args.device,args.batch_size)
    else:
        from brainalign import experiment as e
        if cmd=='run': e.run(args.prepared,args.features,args.config,args.out)
        elif cmd=='plot': e.plot(args.out)
        else: e.collect(args.out)

if __name__=='__main__': main()
