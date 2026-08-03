# Windows Portable版

> [英語正式版 / English version (authoritative)](../en/13_windows_portable.md)

## 成果物

Portable版は、PythonをインストールしていないWindows x64 PCでIB4/FOXO1 Browserを起動するためのZIPパッケージです。Git、`.venv`、固定ドライブ文字には依存しません。

```text
IB4_FOXO1_Portable_Windows_x64_<timestamp>.zip
```

ZIPを、入力画像を置く`TIFF`フォルダーと同じ親ディレクトリへ展開します。USBがD:、F:、G:のいずれになっても構いません。

```text
<USB root>/<PROJECT_NAME>/
  TIFF/
  IB4_FOXO1_Portable_Windows_x64_<timestamp>/
```

## 起動

展開したフォルダー内の`launch_browser.cmd`をダブルクリックします。既定では次を開きます。

```text
Input:   ../TIFF
Project: ./local_project
Port:    8765
```

`local_project`は空フォルダーとして同梱されています。初回起動時に`project.json`などがこのフォルダー内へ作成され、2回目以降も同じプロジェクトを再利用します。入力画像と既存の解析結果はPortable ZIPには含まれません。

異なるプロジェクトを使用する場合はPowerShellから上書きできます。

```powershell
.\launch_browser.ps1 `
  -InputDir <path-to-your-TIFF-folder> `
  -ProjectDir <path-to-your-project-folder> `
  -Port 8765
```

## ドライブ変更

保存済み`project.json`に旧ドライブ文字が残っていても、起動時に明示された現在のInput/Projectディレクトリへ再結合します。元画像は`<InputDir>/<name>`、MIP画像は`<ProjectDir>/mip_inputs/<name>`から再解決します。annotation JSONの座標や解析結果は変更しません。

## 整合性確認

ZIP自体のSHA-256は配布時に別途記録します。展開後の各ファイルは、パッケージ内の`checksums.sha256`で確認できます。

PowerShellでZIPを確認する例：

```powershell
Get-FileHash -Algorithm SHA256 ".\IB4_FOXO1_Portable_Windows_x64_<timestamp>.zip"
```

## 対応範囲

- Windows x64
- CPU解析
- Python 3.12同梱
- Optic nerveマーキングおよびQ1-Q4 FOXO1解析を含む現在のBrowser

CUDA/GPUパッケージ、画像データ、Git履歴、開発用テストは同梱していません。
