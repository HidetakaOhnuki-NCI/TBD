# 01 Installation from GitHub

After the public URL is finalized, obtain the release source or wheel. For analyses reported in a manuscript, record the commit, version, and wheel SHA-256.

## Windows

```powershell
$ProjectRoot = (Resolve-Path .).Path
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r .\environments\requirements-windows-py312.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps .\dist\ib4mask-0.3.0.dev0-py3-none-any.whl
.\.venv\Scripts\ib4-mask.exe self-check
```

## Linux

```bash
export PROJECT_ROOT="$(pwd)"
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r environments/requirements-linux-py312.lock.txt
.venv/bin/python -m pip install --no-deps dist/ib4mask-0.3.0.dev0-py3-none-any.whl
.venv/bin/ib4-mask self-check
```

If you use Apptainer, build the wheel first and run `containers/build.sh` on an Apptainer-compatible Linux host. Save the SHA-256 of the generated `.sif` file.
