# 06 結果をWindowsへ戻す

> [英語正式版 / English version (authoritative)](../en/06_return_results_to_windows.md)

HPC側で次を確認します。

```bash
ib4-mask nuclei-bundle-check "${PROJECT_ROOT}/run/final/endothelial_nuclei"
find "${PROJECT_ROOT}/run/final/endothelial_nuclei" -type f -print0 | sort -z | xargs -0 sha256sum > "${PROJECT_ROOT}/run/final/endothelial_nuclei.sha256"
```

Globusで次の2点をWindows projectへ戻します。

- `run/final/endothelial_nuclei/`全体
- `run/final/endothelial_nuclei.sha256`

Windowsでは転送taskの成功、file数、総byte数を確認し、checksumを照合します。既存Browser projectのannotationを上書きせず、まず別directoryへ受け取り、検証後にproject内の所定位置へatomicに配置してください。`partial`または`incompatible`表示ならreviewを開始しません。
