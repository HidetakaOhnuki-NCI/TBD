# ib4mask 日本語ガイド

> [英語正式版 / English documentation (authoritative)](README.md)

英語版を正式なドキュメントとし、この日本語版は利用者向けの翻訳として提供します。内容に差異がある場合は英語版を参照してください。

`ib4mask`は、RetinaのIB4手動アノテーション、Retinaごとの3成分GMM、IB4マスク平滑化、DAPIからの血管内皮核候補作成、三値ラベルによるactive learning、FOXO1の核・細胞質・総合定量を再現可能に実行するPython packageです。

大画像の核候補作成はBrowserから分離され、ローカルまたはSlurm/Apptainer上でRetina単位に並列・再開できます。Browserは完成した`final/endothelial_nuclei`を取り込んで確認・ラベル付けする場所です。

## 推奨する読む順番

1. [概要](docs/ja/00_概要.md)
2. [GitHubからのインストール](docs/ja/01_GitHubからのインストール.md)
3. [合成データでの動作確認](docs/ja/02_合成データでの動作確認.md)
4. [Biowulfへ移動するファイル](docs/ja/03_Biowulfへ移動するファイル.md)
5. [Slurmジョブ投入](docs/ja/04_Slurmジョブ投入.md)
6. [進捗確認と失敗ジョブ再実行](docs/ja/05_進捗確認と失敗ジョブ再実行.md)
7. [結果をWindowsへ戻す](docs/ja/06_結果をWindowsへ戻す.md)
8. [Browserで核候補を確認](docs/ja/07_Browserで核候補を確認.md)
9. [FOXO1定量](docs/ja/08_FOXO1定量.md)
10. [論文Methodsと引用方法](docs/ja/09_論文Methodsと引用方法.md)
11. [トラブルシューティング](docs/ja/10_トラブルシューティング.md)
12. [FOXO1 Rolling-ball・GMM定量](docs/ja/11_FOXO1_RollingBall_GMM定量.md)
13. [Windows Portable版](docs/ja/13_Windows_Portable版.md)

実データや個人パスをGitHubへ含めないでください。最初に合成データで`ib4-mask self-check`から最終bundle確認まで通すことを推奨します。
