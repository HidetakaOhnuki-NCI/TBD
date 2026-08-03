# 07 Browserで核候補を確認

> [英語正式版 / English version (authoritative)](../en/07_review_nucleus_candidates_in_browser.md)

完成したバンドルをプロジェクトへ配置した後、Browserを起動します。

```powershell
$ProjectRoot = (Resolve-Path .\IB4_manual_project).Path
ib4-mask nuclei-bundle-check (Join-Path $ProjectRoot 'endothelial_nuclei')
ib4-mask annotate --project $ProjectRoot
```

Browserの核確認画面では、状態が`ready`のバンドルだけを開きます。DAPI、IB4、平滑化IB4、核境界、候補IDを重ね合わせ、核だけが選ばれているか、血管ループ内の背景網膜核が除外されているか、隣接するZ面の重複が適切に連結されているかを確認します。

各候補に`endothelial`、`non-endothelial`、`uncertain`の三値ラベルを付けます。active learningでは`uncertain`に近い候補を優先しますが、ML予測とユーザーラベルは別々に保存します。核候補を準備またはインポートしただけでは、既存のアノテーションは上書きされません。十分な三値ラベルを取得して目視確認を終えた後、モデルを明示的に承認します。
