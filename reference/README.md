# Vendored reference implementation — not our code

Everything in this directory is **DeepSeek's**, copied verbatim from
[deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)
(MIT licensed, © DeepSeek). Nothing here has been modified.

| File | Upstream path |
|---|---|
| `model.py` | `inference/model.py` |
| `kernel.py` | `inference/kernel.py` |
| `convert.py` | `inference/convert.py` |
| `generate.py` | `inference/generate.py` |
| `config.json` | `inference/config.json` |
| `requirements.txt` | `inference/requirements.txt` |
| `encoding_dsv4.py` | `encoding/encoding_dsv4.py` |

## Why it is vendored rather than fetched

It is the **specification** this port is validated against. `tests/` imports
`model.py` directly and runs its modules — stubbing only the TileLang GPU kernels,
which cannot execute on a Mac — so the parity numbers compare against the shipped
implementation rather than against our reading of it. Pinning it in-tree means a
test result is reproducible against a known revision instead of whatever upstream
happens to serve later.

Re-fetch with:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil, os
R = "deepseek-ai/DeepSeek-V4-Flash-0731"
for f in ["inference/model.py", "inference/kernel.py", "inference/convert.py",
          "inference/generate.py", "inference/config.json",
          "inference/requirements.txt", "encoding/encoding_dsv4.py"]:
    shutil.copy(hf_hub_download(R, f), os.path.basename(f))
PY
```
