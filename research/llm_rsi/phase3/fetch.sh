#!/bin/bash
# Run at the repository root. No writes to a global model cache.
set -eu
umask 077
[ -d "$HOME/tmp" ] || mkdir -m 0700 "$HOME/tmp"
[ "$(python3 -c 'import os,stat;print(oct(stat.S_IMODE(os.stat(os.path.expanduser("~/tmp")).st_mode)))')" = 0o700 ]
task_tmp="$(mktemp -d "$HOME/tmp/pi-graph-model.XXXXXX")"
trap 'if [ -d "$task_tmp" ]; then rm -r -- "$task_tmp"; fi' EXIT
export TMPDIR="$task_tmp" TMP="$task_tmp" TEMP="$task_tmp"
set -o pipefail
model=research/llm_rsi/phase3/artifacts/Qwen3-4B-Instruct-2507-4bit
mkdir -p "$model"
export UA='OpenAI File Downloader, XaiImageApiFetch/1.0' REPO=mlx-community/Qwen3-4B-Instruct-2507-4bit REV=50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b MODEL_DIR="$model"
python3 -B -u - <<'PY'
import os,json,hashlib,subprocess
from pathlib import Path
root=Path(os.environ["MODEL_DIR"])
repo=os.environ["REPO"]
rev=os.environ["REV"]
base="https://huggingface.co/"
args=['curl','-A',os.environ['UA'],'-fSsL','--connect-timeout','15','--retry','3']
raw=subprocess.check_output(args+[base+"api/models/"+repo+"/revision/"+rev+"?blobs=true"])
meta=json.loads(raw)
assert meta["sha"]==rev
(root/"revision.json").write_bytes(raw)
for entry in sorted(meta["siblings"],key=lambda a:a["size"]):
    name=entry["rfilename"]
    if name.startswith(".") or Path(name).name!=name: continue
    dest=root/name
    tmp=Path(os.environ["TMPDIR"])/name
    def check(path):
        if path.stat().st_size!=entry['size']: return False
        if 'lfs' in entry:
            with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()==entry['lfs']['sha256']
        return hashlib.sha1(b'blob '+str(entry['size']).encode()+b'\0'+path.read_bytes()).hexdigest()==entry['blobId']
    if dest.exists():
        assert check(dest),name
        continue
    print("Retrieving",name,entry['size'],flush=True)
    subprocess.run(args+["-o",str(tmp),base+repo+"/resolve/"+rev+"/"+name],check=True)
    assert check(tmp),name
    tmp.rename(dest)
print("Verified",rev, next(x["lfs"]["sha256"] for x in meta["siblings"] if x["rfilename"]=="model.safetensors"))
PY
