# 09 論文Methodsと引用方法

> [英語正式版 / English version (authoritative)](../en/09_methods_and_citation.md)

論文で解析方法を報告する場合は、最低限、次を記録します。

- software version、commit、wheel SHA-256
- configuration hash、manifest hash、入力checksum
- Apptainer definitionとcontainer SHA-256
- Retina数、DAPIのplaneごとの3成分GMM、中間+最右成分の核support
- topology-aware IB4 smoothing、tiled watershed、adjacent-Z linking
- FOXO1-independentなcandidate features
- 三値の目視確認、ML予測との分離、モデル承認基準
- 核・細胞質・unionのFOXO1集計法
- 2D IB4 union解析では、Zごとの100 µm Rolling-ball、補正後最大値投影、Retina別3成分GMM、middle–strong境界
- FOXO1陽性面積と補正合計輝度、Retina別histogram/QCの目視確認

2D IB4 union内のFOXO1定量を報告する場合は、[FOXO1 Rolling-ball・GMM定量](11_FOXO1_RollingBall_GMM定量.md)のMethods記載例と引用一覧を使用してください。旧方式の「IB4 union外の中央値をRetina全体から一律減算した」とは記載しません。

「全候補が内皮核である」と断定せず、画像特徴に基づく候補と目視確認を用いたことを明記します。正式なリポジトリURL、DOI、著者、ライセンスが確定するまでは、仮の引用情報を論文へ固定しません。リリース時の`CITATION.cff`を引用情報の正本とします。
