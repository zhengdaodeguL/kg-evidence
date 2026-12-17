"""下载 MetaQA 的固定版本，核对每个文件的 SHA-256。"""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
BASE = 'https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643/'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(download=False):
    manifest = json.loads((ROOT / 'sha256.json').read_text(encoding='utf-8'))
    DATA.mkdir(exist_ok=True)
    for name, expected in manifest.items():
        dest = DATA / name
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f'{dest} 校验失败，请先检查已有文件')
            continue
        if not download:
            raise FileNotFoundError(f'缺少 {name}，请先执行 python fetch.py')
        src = 'kb/kb.txt' if name == 'kb.txt' else f'{name[0]}-hop/vanilla/qa_{name[2:]}'
        for attempt in range(3):
            try:
                with urllib.request.urlopen(BASE + src, timeout=90) as stream:
                    blob = stream.read()
                if hashlib.sha256(blob).hexdigest() != expected:
                    raise ValueError(f'{name} 下载不完整')
                dest.write_bytes(blob)
                print(name, len(blob), 'bytes')
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


if __name__ == '__main__':
    check(download=True)
    print('MetaQA 校验通过')
