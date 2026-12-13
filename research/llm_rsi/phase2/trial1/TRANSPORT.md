# Trial 1 · inference receipts

[Annotated capture](transport.txt) · [original 3114 primary output](primary-3114-receipt.txt) · [transport rule](../TRIAL1.md#sealed-examination) · [launcher](../blind.sh#L58-L74)

The local SSH stream broke during seed 3114's repeat. We lost the
launcher copy of the primary receipt and the repeat start time. The
original launcher and GPU worker continued. No model ran again for
this recovery. The recovery times below are UTC on 12 December 2026. The final
repeat finished on 13 December UTC.

* The first capture ends at `begin primary 3114`. At 23:38:28,
  while the repeat was running, we copied the original primary
  worker's stdout and the SHA-256 digests of both its logs and its
  manifest. [Commit 29c6f31](https://github.com/domainus/ai/commit/29c6f31679c67a245d835628d9bbc2d72e7ddf5b)
  pins that copy. The last progress line after `end-primary` is
  from the repeat.
* By 23:40:48 we had retransmitted the one receipt from that same
  stdout over SSH. The worker emits `inference SEED SHA BYTES`.
  The launcher adds the tag `receipt primary`. The block below
  reproduces only the read and print operations of lines 65–68
  and 70. The manifest hash checks the emitted digest. It never
  supplies a missing digest.
* We read the surviving launcher's original output pipe. The
  suffix starts with the repeat receipt, followed by `matched 3114`
  at 23:41:26. Transfer of this seed's inference files and repeat
  proof started at 23:42:00 and passed local checks by 23:42:34.
  A second SSH interruption between the launch and first receipt
  of 3115 lost no lines. The 216-byte part already received and
  the rest of the suffix together match the remote copy.
* Before local acceptance we checked all 32 receipt payloads against
  the worker stdout files, all 16 primary archives and all repeat
  manifests. There were no stderr bytes. Both passes used the same
  freeze and dispatch ticket. All 16 pairs matched. The challenge
  journal still ended at dispatch.

The registration permits a retry that copies the same locked bytes.
This is an annotated composite. It cannot establish uninterrupted
observation, a missing start time, or independent hardware attestation.
The time and process evidence relies on the study's trusted operator.
The two `#` lines in the capture mark segment boundaries. No launch
time was imputed. At acceptance the journal binds the entire composite, annotations included.

## Retransmission

In the GPU study directory after checking the host and user, we ran
the following read-only commands with shell error checking enabled.

```bash
test "$(sha256sum blind-logs/3114.primary | cut -d" " -f1)" = 177ea586f59a26fb93942350b22ba00e00f1ddcfc45893cb79abad60f8b9567a
test ! -s blind-logs/3114.primary.err
log=blind-logs/3114.primary; seed=3114; pass=primary; dest=blind/3114
[[ "$(grep -c '^inference ' "$log")" == 1 ]] || exit 1
receipt="$(grep '^inference ' "$log")"
proof_sha="$(sha256sum "$dest/manifest.json" | cut -d' ' -f1)"
[[ "$receipt" =~ ^inference\ $seed\ $proof_sha\ [1-9][0-9]*$ ]] || exit 1
echo "receipt $pass $receipt"
```

## Check the segments

From the repository root, the following checks the pinned primary
bytes, both capture boundaries, and the 16 receipt pairs. The
[release checks](../EVIDENCE.md) also compare digests to the journal.
Neither check opens the exam.

```python
from hashlib import sha256
from pathlib import Path

root = Path("research/llm_rsi/phase2/trial1")
pin = (root / "primary-3114-receipt.txt").read_bytes()
assert sha256(pin).hexdigest() == "6078beb8e14616f8f0bd8ba253d664d37bd5989bb64214ce922ae5bee70e038e"
worker = pin.split(b"\n", 4)[-1].split(b"end-primary\n")[0]
assert sha256(worker).hexdigest() == pin.splitlines()[1].split()[0].decode()
prefix, retry, suffix = (root / "transport.txt").read_bytes().split(b"# ")
retry = retry.split(b"\n", 1)[1]
suffix = suffix.split(b"\n", 1)[1]
assert sha256(prefix).hexdigest() == "444be40c1693afbb33a88395fd2ea425995232729a8e7e4908a7a013a5488a83"
assert sha256(retry).hexdigest() == "3d8dd15793f3a3a4e49cfcebd9a8348002239104a0bbc8421cab0c1b3386e46a"
assert sha256(suffix).hexdigest() == "88a945afe4c07397683f3a9eb282a9ab80190cf1191646591b31b0e52f89b272"
assert retry == b"receipt primary " + worker.splitlines(keepends=True)[-1]
assert retry.split()[4] == pin.splitlines()[3].split()[0]
assert suffix.splitlines()[0].split()[2:] == retry.split()[2:]
lines = (prefix + retry + suffix).splitlines()
receipts = [x.split() for x in lines if x.startswith(b"receipt ")]
assert len(receipts) == 32
for i in range(16):
    a, b = receipts[2*i:2*i+2]
    assert (a[1], b[1]) == (b"primary", b"repeat")
    assert a[2:5] == b[2:5] and int(a[3]) == 3101+i
    assert a[2] == b"inference" and len(bytes.fromhex(a[4].decode())) == 32
    assert int(a[5]) > 0 and int(b[5]) > 0
print("16 pairs, all worker digests match")
```
