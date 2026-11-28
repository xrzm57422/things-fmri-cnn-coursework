import contextlib
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''): h.update(block)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

def read_json(path):
    with open(path, encoding='utf-8-sig') as f: return json.load(f)

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def save_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f: np.save(f, values, allow_pickle=False)
    os.replace(tmp, path)

@contextlib.contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / '.run.lock'
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'{p} exists. Check that no process is running before removing a stale lock.')
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try: yield
    finally: p.unlink(missing_ok=True)

def contract(directory, value):
    p = Path(directory) / 'contract.json'
    if p.exists() and read_json(p) != value:
        raise RuntimeError(f'Configuration/input changed at {p}; use a NEW output directory.')
    write_json(p, value)

def code_hash():
    return fingerprint({str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'brainalign').glob('*.py'))})
