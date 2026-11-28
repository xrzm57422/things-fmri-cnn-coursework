"""Server-side downloads only. No download occurs when importing this module."""
import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from .common import write_json, sha256, lock
from .features import WEIGHTS

FMRI_URL='https://ndownloader.figshare.com/files/43635873'
FMRI_SIZE=42955087212
FMRI_MD5='5f8c5f136c780169a98ee4baf27d1d96'

def get_json(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=40) as r: return json.load(r)
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)

def file_digest(path, algorithm):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()

def download(url, target, size=None, md5=None, sha_prefix=None):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    def verify(p):
        if size is not None and p.stat().st_size!=size: return False
        if md5 and file_digest(p,'md5')!=md5: return False
        if sha_prefix and not sha256(p).startswith(sha_prefix): return False
        return True
    if target.exists():
        if not verify(target): raise ValueError(f'Existing file failed integrity checks: {target}; inspect it before replacing')
        print(f'Already downloaded and verified: {target}',flush=True); return
    part=target.with_name(target.name+'.part')
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        if size is not None and offset>size: raise ValueError('Partial download larger than expected')
        if size is not None and offset==size: break
        req=urllib.request.Request(url,headers={'User-Agent':'THINGS-course-research/1.0',
                                               **({'Range':f'bytes={offset}-'} if offset else {})})
        try:
            with urllib.request.urlopen(req,timeout=90) as r:
                if offset and r.status!=206: raise RuntimeError('Server did not honor resume Range; partial file preserved. Use another network or download URL.')
                if offset and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Resume Content-Range mismatch')
                expected=r.headers.get('Content-Length')
                received=0; last=time.monotonic()
                with open(part,'ab' if offset else 'wb') as f:
                    while True:
                        block=r.read(8*1024**2)
                        if not block: break
                        f.write(block); received+=len(block)
                        if time.monotonic()-last>15:
                            print(f'{target.name}: {(offset+received)/1024**3:.2f} GiB downloaded',flush=True); last=time.monotonic()
                if expected and received!=int(expected): raise IOError('Truncated download; will resume')
            break
        except Exception as e:
            if attempt==5: raise
            print(f'Download retry {attempt+1}/6: {e}',flush=True); time.sleep(min(2**attempt,20))
    if not verify(part): raise ValueError(f'Download failed checksum/size: {part}; preserved for inspection')
    os.replace(part,target)
    print(f'DOWNLOADED {target}',flush=True)

def safe_extract(archive, output, password=None, select=None):
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or info.filename.startswith('__MACOSX/'): continue
            if select and not select(info.filename): continue
            dest=(output/info.filename).resolve()
            if not dest.is_relative_to(output): raise ValueError('Unsafe archive path')
            if dest.exists():
                if dest.stat().st_size!=info.file_size: raise ValueError(f'Existing extracted file size mismatch: {dest}')
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_name(dest.name+'.extracting')
            print(f'Extracting {info.filename} ({info.file_size/1024**3:.2f} GiB)',flush=True)
            with z.open(info,pwd=password.encode() if password else None) as src, open(tmp,'wb') as dst:
                shutil.copyfileobj(src,dst,length=8*1024**2) # zipfile verifies CRC on complete read
            os.replace(tmp,dest)

def fmri(root, subjects):
    root=Path(root)
    with lock(root/'downloads'):
        archive=root/'downloads'/'betas_csv.zip'
        download(FMRI_URL,archive,FMRI_SIZE,FMRI_MD5)
        subjects=set(subjects)
        safe_extract(archive,root/'raw',select=lambda name:any(f'/sub-{s}_' in name for s in subjects))
        write_json(root/'raw'/'fmri_source.json',{'article':'20492835','version':2,'file_id':43635873,
                   'url':FMRI_URL,'md5':FMRI_MD5,'zip_bytes':FMRI_SIZE,'subjects_extracted':sorted(subjects)})

def model_weights(root):
    with lock(root):
        for name,(filename,url,_) in WEIGHTS.items():
            download(url,Path(root)/filename,sha_prefix=filename.split('-')[1].split('.')[0])

def osf_files(url):
    """Walk the public OSF storage listing, including paginated directories."""
    while url:
        obj=get_json(url)
        for item in obj['data']:
            attr=item['attributes']
            if attr['kind']=='folder':
                related=item['relationships']['files']['links']['related']
                yield from osf_files(related['href'] if isinstance(related,dict) else related)
            else: yield item
        url=obj.get('links',{}).get('next')

def images(root):
    root=Path(root); dest=root/'image_archives'
    with lock(dest):
        # Official root listing verified 2026-11-26. Fixed original archive,
        # not the similarly named THINGSplus-CC0 replacement photographs.
        records=[
          {'name':'images_THINGS.zip','url':'https://osf.io/download/rdxy2/',
           'bytes':5022473688,'md5':'3c018a7c37ac41ff7d84d7683fea0630','version':1},
          {'name':'password_images.txt','url':'https://osf.io/download/j6a3m/',
           'bytes':345,'md5':'ab212aaedfcc3a290afbc03ce08bd81c','version':2},
          {'name':'LICENSE','url':'https://osf.io/download/52wrx/',
           'bytes':3647,'md5':'20d79058bc7d067c6cef5fefba255dff','version':3}]
        write_json(dest/'osf_manifest.json',records)
        for record in records:
            download(record['url'],dest/record['name'],size=record['bytes'],md5=record['md5'])
        print('Original image archives downloaded. Read the publisher description/password text, then run unpack-images with that password.',flush=True)

def unpack_images(root,password):
    root=Path(root); archives=sorted((root/'image_archives').glob('*.zip'))
    if not archives: raise FileNotFoundError('No image ZIP archives downloaded')
    for p in archives: safe_extract(p,root/'images',password=password)
