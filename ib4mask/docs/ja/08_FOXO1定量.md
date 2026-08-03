# 08 FOXO1定量

> [英語正式版 / English version (authoritative)](../en/08_foxo1_quantification.md)

FOXO1定量には、目的の異なる2つのworkflowがあります。

## A. 推奨: Browserで行う2D IB4領域内のFOXO1定量

核候補、DAPI、MLモデルを使わず、平滑化したIB4陽性領域全体のFOXO1を解析します。BrowserでIB4解析を完了した後、次を選択します。

```text
Generate 2D IB4 union and quantify FOXO1
```

各ch01 Z面に100 µm Rolling-ball局所背景補正を行ってから最大値投影し、2D IB4 union内の輝度をRetina別3成分GMMで分割します。middle成分とstrong成分の境界以上をFOXO1陽性とし、主指標としてFOXO1陽性面積と合計輝度を出力します。

出力先:

```text
<project>/foxo1_rolling_ball_gmm_quantification/
```

操作、数式、出力、QC、hardware、Methods、引用の詳細は[FOXO1 Rolling-ball・GMM定量](11_FOXO1_RollingBall_GMM定量.md)を参照してください。

この解析が支持する表現は「全Z面の平滑化IB4 union内における、局所背景補正FOXO1陽性signal」です。核内FOXO1、単一細胞FOXO1、核/細胞質比は支持しません。

## B. 核・細胞質を分ける従来のFOXO1定量

承認済みの核候補モデルを用いる場合は、次を実行します。

```bash
ib4-mask foxo1-quantify "${PROJECT_ROOT}/IB4_manual_project" \
  --input "${PROJECT_ROOT}/images" \
  --metadata "${PROJECT_ROOT}/metadata"
```

このワークフローでは、DAPI由来の採用核と承認済みモデルを使い、核、推定細胞質、結合領域を分けます。出力と解釈は、Browserの2D IB4 union解析とは異なります。
