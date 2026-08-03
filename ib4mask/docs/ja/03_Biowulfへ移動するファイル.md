# 03 Biowulfへ移動するファイル

> [英語正式版 / English version (authoritative)](../en/03_files_to_transfer_to_biowulf.md)

`${PROJECT_ROOT}`はLinux側の作業directory、`$ProjectRoot`はWindows側で今回の転送用に作るstaging directoryです。個人名や固定絶対pathはコマンドへ埋め込まないでください。

## 必要なファイル

核候補作成だけに必要なものは次です。

```text
transfer/
├── images/                 # 対応する ch00.tif (DAPI) と ch02.tif (IB4)
├── metadata/               # Leica metadata、Z位置対応に必要
├── project_inputs/
│   ├── project.json
│   ├── annotations.json
│   ├── per_retina_GMM_summary.csv
│   └── results/            # Retina ROI、IB4 masksなどplannerが参照する結果
├── dist/                   # wheel
├── containers/             # Apptainer definition/helper
├── environments/           # hashed lock
└── hpc/                    # Slurm scripts
```

後でFOXO1定量もHPCで行う場合は、同じRetina名の`ch01.tif`も必要です。核候補作成だけならch01は不要で、FOXO1-independentであることを保てます。`ib4-mask nuclei-plan`が報告するtask数とRetina数を転送前の期待file数として記録します。

## 移動しないファイル

次は再生成可能、途中状態、または公開不適切なので移動しないでください。

- overlay画像、preview画像、histogram PNG
- `.work`、`logs`、cache、仮想環境
- 途中まで生成されたnucleus output、古い`final/endothelial_nuclei`
- Browser用一時file、認証情報、秘密鍵

## Windowsでstagingと容量を確認

```powershell
$ProjectRoot = (Resolve-Path .\transfer).Path
Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Group-Object Extension | Select-Object Name,Count
(Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Measure-Object Length -Sum).Sum
Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File |
  Get-FileHash -Algorithm SHA256 |
  Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $ProjectRoot 'checksums.sha256.csv')
```

## Globus

Globusでは`transfer` directory全体を`${PROJECT_ROOT}/transfer`へ選択します。source/destinationのfile数と総byte数を比較し、Globus taskがSUCCEEDEDになってから先へ進みます。Linux側でも`sha256sum`等でchecksumを照合し、不一致が1件でもあれば解析を開始しません。

HPCから戻す必要がある最小結果は`${PROJECT_ROOT}/run/final/endothelial_nuclei`です。taskの中間directory全体を戻す必要はありません。
