# 01 GitHubからのインストール

> [英語正式版 / English version (authoritative)](../en/01_installation_from_github.md)

公開URL確定後、release sourceまたはwheelを取得します。論文解析ではcommit、version、wheel SHA-256を記録してください。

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

Apptainerを使う場合は、先にwheelを作り、`containers/build.sh`をApptainer対応Linux hostで実行します。生成した`.sif`のSHA-256を保存してください。
