# 11 FOXO1 Rolling-ball・GMM定量

> [英語正式版 / English version (authoritative)](../en/11_foxo1_rolling_ball_gmm_quantification.md)

## 目的

この工程は、各Retinaの平滑化した2D IB4陽性領域内で、局所背景を補正したFOXO1シグナルを定量します。主指標は **FOXO1陽性面積** と **FOXO1陽性ピクセルの合計輝度** です。核候補、DAPI、active learningモデルは使わず、核内・細胞質を分離しません。

Browserの **Generate 2D IB4 union and quantify FOXO1** を選択すると実行されます。既存のアノテーション、保存済みIB4 GMM、IB4マスク、および旧出力`foxo1_ib4_union_quantification`は変更しません。

## 解析の順序

Retinaごとに次を行います。

1. 各Zのch01画像と、そのZのvalid Retina ROIを読みます。
2. XY calibrationから`100 µm / pixel size (µm)`を計算し、各Zへ100 µm Rolling-ballを適用します。
3. 各pixelを`max(元のFOXO1強度 - 局所背景面, 0)`で補正します。
4. 補正後の全Zについてpixel単位の最大値投影（maximum-intensity projection、最大値投影）を作ります。SumとMeanは使いません。
5. Zごとの平滑化IB4 maskをlogical ORし、2D IB4 unionを作ります。測定可能範囲は全Zのvalid ROIのintersectionです。
6. `valid ROI intersection ∩ 2D IB4 union`の補正輝度を`log1p`変換し、Retinaごとに3成分`GaussianMixture`をfitします。
7. 平均が小さい順にbackground、middle、strongと並べ、middle成分とstrong成分の事後確率が切り替わる境界をFOXO1陽性閾値とします。
8. 閾値以上のpixelについて、FOXO1陽性面積、IB4 union内の陽性率、合計輝度、平均、中央値、最大値を出力します。

3成分GMMは`scikit-learn`の`GaussianMixture(n_components=3, covariance_type="full", n_init=5, max_iter=500, reg_covar=1e-6, random_state=17)`です。最大200,000 pixelをRetina名から決まる再現可能なseedでsampleします。

## Rolling-ball実装と高速化

CPU referenceは`scikit-image`の`skimage.restoration.rolling_ball`を使用します。原理はSternbergのRolling-ball背景推定です。半径が100 pixelを超える場合は、ImageJの大半径処理を参考に、valid ROIを考慮した8倍minimum pooling、縮小画像での背景推定、bilinear enlargementを行います。ROI外の暗いpixelが背景面へ混入しないよう、pooling時にはROI外を除外します。

主な関数と責務は次のとおりです。

| Module / function | 役割 |
|---|---|
| `foxo1_background.RollingBallConfig` | 100 µm半径、100 pixelの高速化境界、縮小率8を固定 |
| `correct_foxo1_plane_cpu` | CPU referenceによるZ単位の局所背景推定・減算 |
| `hardware.detect_hardware` | CPU core、論理CPU、利用可能RAM、CUDA GPUを検出 |
| `hardware.choose_execution_plan` | 画像寸法、Z数、RAM見積りから安全な並列数を決定 |
| `correct_foxo1_plane_gpu` | CuPy/cuCIMによるCUDA処理 |
| `validate_gpu_backend` | 合成gradient・spot画像でCPUとの数値等価性を検査 |
| `fit_foxo1_gmm` | Retina別3成分GMMとmiddle–strong境界を推定 |
| `quantify_foxo1_positive` | FOXO1陽性面積と合計輝度などを計算 |
| `run_foxo1_rolling_ball_project` | Retina単位の再開、一時保存した結果の検証と最終確定、チェックサム、集約CSVを管理 |

CPU/RAM/GPUは実行時に自動検出します。CPU処理ではRetinaは逐次、Z層だけをprocess並列化します。利用可能RAMから`max(総RAMの25%, 4 GiB)`を予約し、full-resolution float画像と作業領域の見積りで同時worker数を制限します。

GPUはNVIDIA CUDA、CuPy、cuCIMが利用できる場合だけ候補になります。最初にCPU referenceとの等価性を検証し、不一致、CUDA out of memory、依存package不足の場合は、そのRetinaをCPUへfallbackします。Intel Iris XeなどCUDA非対応GPUは使用せず、CPU fallback理由をJSONへ残します。CPU/GPUで科学的な判定を変えません。

CUDA 12環境では、標準CPU環境を作った後に次を追加できます。

```bash
python -m pip install ".[gpu-cu12]"
```

ApptainerでGPUを渡す場合は`apptainer exec --nv ...`を使います。ただし、公開CPU imageはCPU referenceを再現する構成であり、CUDA用imageには同じwheelと`gpu-cu12` extraを固定してbuildしてください。

## 出力

新しい結果は次へ保存されます。

```text
<project>/foxo1_rolling_ball_gmm_quantification/
```

全Retina共通:

- `retina_summary.csv`: Retina別の閾値、陽性面積、陽性率、合計輝度、backend、時間の一覧
- `run_config.json`: 実行設定、hardware、software version、config hash
- `run_state.json`: 完了・失敗Retinaと再開情報
- `checksums.sha256`: 集約ファイルの検証値

Retinaごとの`retinas/<Retina ID>/`:

- `*_smooth_IB4_union_2D_mask.tif`: Z間logical OR後の2D IB4 mask（uint8、0/255）
- `*_FOXO1_rolling_ball_normalized_max_projection.tif`: Zごとに補正後、最大値投影したfloat32画像
- `*_FOXO1_positive_mask.tif`: Retina別GMM閾値以上のpixel（uint8、0/255）
- `*_FOXO1_GMM_histogram.png`: 線形輝度histogramとlog1p 3成分GMM、閾値
- `*_FOXO1_GMM_histogram.csv` / `.json`: graphと同じbin、相対頻度、component曲線、閾値
- `*_FOXO1_IB4_union_QC.png`: IB4 unionとFOXO1陽性領域の重ね合わせ
- `*_quantification.json`: calibration、GMM parameter、hardware、backend、fallback、stage時間、hash
- `checksums.sha256` / `SUCCESS`: 完全性と再開判定

BrowserではQC画像とGMM histogramをRetinaごとに開けます。QCのFOXO1陽性maskが局所的な明瞭シグナルと一致すること、histogramでmiddle–strong境界が妥当な位置にあることを必ず確認してください。

## 解釈上の限界

- 3成分分布とmiddle–strong境界を全Retinaに仮定します。componentの重なりが強いRetinaでは目視QCが必要です。
- 合計輝度は局所背景補正後のarbitrary fluorescence unitsの総和です。面積の異なるRetina間では、陽性面積も併記してください。
- Rolling-ball半径100 µmは、解析前に想定するFOXO1 foreground構造より十分大きいことを確認してください。
- この結果は「2D IB4陽性領域内のFOXO1陽性signal」であり、内皮核、単一細胞、核/細胞質比を直接表しません。
- 最大値投影はZ間の希釈を避けますが、単一Zの高輝度noiseにも影響されます。QCと元Z画像を保持してください。

## Methods記載例

FOXO1画像の各Z面について、Sternbergのrolling-ball法を実装したscikit-imageを用い、物理半径100 µmの局所背景面を推定した。各ピクセルを`max(I - B, 0)`として補正し、補正済みZ面の最大値投影を作成した。平滑化したZ別IB4陽性マスクの論理和と、全Z面で有効なRetina ROIとの共通領域内にある補正FOXO1輝度を`log1p`変換し、Retinaごとに3成分Gaussian mixture modelで解析した。平均輝度順の`middle`成分と`strong`成分の事後確率境界をFOXO1陽性閾値とし、閾値以上の面積および補正輝度の総和を定量した。ソフトウェアバージョン、設定ハッシュ、入力チェックサム、較正値、GMMパラメーター、実行バックエンドを各RetinaのJSONに記録した。

## 引用

1. Sternberg SR. Biomedical Image Processing. *Computer*. 1983;16(1):22–34. https://doi.org/10.1109/MC.1983.1654163
2. van der Walt S, et al. scikit-image: image processing in Python. *PeerJ*. 2014;2:e453. https://doi.org/10.7717/peerj.453
3. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *JMLR*. 2011;12:2825–2830. https://doi.org/10.5555/1953048.2078195
4. Harris CR, et al. Array programming with NumPy. *Nature*. 2020;585:357–362. https://doi.org/10.1038/s41586-020-2649-2
5. Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*. 2020;17:261–272. https://doi.org/10.1038/s41592-019-0686-2
6. Schneider CA, Rasband WS, Eliceiri KW. NIH Image to ImageJ: 25 years of image analysis. *Nature Methods*. 2012;9:671–675. https://doi.org/10.1038/nmeth.2089
7. cuCIM documentation, Rolling-ball API and GPU acceleration: https://docs.rapids.ai/api/cucim/stable/api/

