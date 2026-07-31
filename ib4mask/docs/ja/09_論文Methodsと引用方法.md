# 09 論文Methodsと引用方法

[英語Methods template](../methods_template.md)を複製し、角括弧を実測値に置換します。最低限、次を記録します。

- software version、commit、wheel SHA-256
- configuration hash、manifest hash、入力checksum
- Apptainer definitionとcontainer SHA-256
- Retina数、DAPIのplaneごとの3成分GMM、中間+最右成分の核support
- topology-aware IB4 smoothing、tiled watershed、adjacent-Z linking
- FOXO1-independentなcandidate features
- 三値human review、ML予測との分離、model承認基準
- 核・細胞質・unionのFOXO1集計法
- 2D IB4 union解析では、Zごとの100 µm Rolling-ball、補正後最大値投影、Retina別3成分GMM、middle–strong境界
- FOXO1陽性面積と補正合計輝度、Retina別histogram/QCの目視確認

2D IB4 union内のFOXO1定量を報告する場合は、[FOXO1 Rolling-ball・GMM定量](11_FOXO1_RollingBall_GMM定量.md)のMethods記載例と引用一覧を使用してください。旧方式の「IB4 union外の中央値をRetina全体から一律減算した」とは記載しません。

「全候補が内皮核である」と断定せず、画像特徴に基づく候補とUser reviewを用いたことを明記します。正式なrepository URL、DOI、author/licenseが確定するまでは仮のcitationを論文へ固定しません。release時の`CITATION.cff`を引用情報のsource of truthにします。
