# 07 Browserで核候補を確認

完成bundleをprojectへ配置後、Browserを起動します。

```powershell
$ProjectRoot = (Resolve-Path .\IB4_manual_project).Path
ib4-mask nuclei-bundle-check (Join-Path $ProjectRoot 'endothelial_nuclei')
ib4-mask annotate --project $ProjectRoot
```

Browserの核review画面は`ready` bundleだけを開きます。DAPI、IB4、平滑化IB4、核境界、候補IDを重ね合わせ、核だけが選ばれているか、血管loop内の背景網膜核が除外されているか、隣接Zの重複が適切にlinkされているかを確認します。

各候補を`endothelial`、`non-endothelial`、`uncertain`の三値でlabelします。active-learningではuncertainに近い候補を優先しますが、ML予測とUser labelは別に保存します。既存annotationsは、核候補を準備・importしただけでは上書きしません。modelは十分な三値labelと視覚検証後に明示承認します。
