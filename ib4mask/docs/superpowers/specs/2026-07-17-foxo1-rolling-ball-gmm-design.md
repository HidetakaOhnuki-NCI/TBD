# FOXO1 Rolling-ball補正・Retina別3成分GMM定量 設計仕様

作成日: 2026-07-17  
対象: `ib4mask` Browser版の「2D IB4 union and FOXO1 quantification」

## 1. 目的

現行方式は、ch01のmaximum intensity projection（MIP）に対し、「有効Retina ROI内かつ2D IB4 union外」の単一中央値をRetina全体から減算している。この方式では、組織内の照明ムラ、染色ムラ、自家蛍光の空間差が残り、面積の大きい低強度背景が弱い真のFOXO1シグナルを支配し得る。

新方式では、各Z層のch01を100 µmのrolling-ball法で局所背景補正した後にMIPを作る。2D IB4 union内だけをRetina別3成分Gaussian mixture model（GMM）で解析し、中間成分と最強成分の確率密度交点をFOXO1陽性閾値とする。主要評価値をFOXO1陽性面積およびFOXO1陽性ピクセルの補正後合計輝度値へ変更する。

## 2. 採用方式と根拠

### 2.1 Rolling-ballアルゴリズム

- Sternberg（1983）が提案したrolling-ball background estimationを使用する。
- Python実装には `skimage.restoration.rolling_ball` を使用する。
- 背景は暗く、対象シグナルは明るい画像として処理する。
- 補正値は各Z層で `max(ch01 - local_background, 0)` とする。除算補正は行わない。
- 半径は物理単位100 µmに固定し、各RetinaのXY calibrationからpixel半径へ変換する。
- 画像強度はfloat32で処理し、減算後の負値を0にする。

### 2.2 大半径用高速化

本データでは100 µmが約277 pxに相当する。フル解像度rolling-ballは計算量が半径の二乗に比例し、実用的でない。このためImageJ legacy rolling-ball実装の大半径処理を踏襲する。

1. pixel半径が100 pxを超える場合、縮小係数を8とする。
2. 各8×8領域について、有効Retina ROI内の最小ch01値を縮小画像へ格納する。
3. 有効画素がない縮小セルは、縮小ROI上の最近傍有効セル値で埋める。
4. 縮小画像に対し、物理半径を維持した `radius_px / 8` のrolling-ballを実行する。
5. 得られた背景面を双線形補間で元解像度へ戻す。
6. 元のch01から背景面を減算し、有効Retina ROI外を0にする。

ImageJのlegacy実装も、半径100 px超で縮小係数8、縮小領域の最小値、背景面の双線形拡大を用いる。本実装はこの高速化規則とSternberg法を組み合わせる。ImageJとのbitwise一致は主張せず、アルゴリズム、物理半径、縮小係数、ライブラリversionをprovenanceへ保存する。

### 2.3 CPU・メモリ・GPU適応型実行

実行開始時と各Retina開始前に、物理CPU core数、論理CPU数、総RAM、利用可能RAM、GPU名、GPU memory、CUDA runtime、CuPy、cuCIMを検出する。

CPU backend:

- Retina間は逐次処理し、同一Retina内のZ層をprocess単位で並列処理する。
- 各Z workerは補正済みZ画像を一時float32 TIFFへ保存し、親processはmemmapで1枚ずつ読みMIPを更新する。巨大配列をprocess間転送しない。
- CPU上限は `物理core数 - 1` とする。
- RAM予約は `max(総RAMの25%, 4 GiB)` とする。
- 1 workerの予測peak memoryを画像shapeから算出し、`min(Z層数, CPU上限, memory上限)` でZ worker数を決める。最低1 workerとする。
- Z workerを複数起動する場合、各process内のscikit-image worker数を分割し、CPU oversubscriptionを防ぐ。

CUDA GPU backend:

- NVIDIA CUDA GPU、互換CuPy、互換cuCIM、十分なfree VRAMがすべて利用可能な場合だけ自動選択する。
- rolling-ballは `cucim.skimage.restoration.rolling_ball` を用い、物理半径100 µmとdownscale 8を適用する。
- 縮小、rolling-ball、背景減算、Z-MIP、histogram集計、positive-mask生成を可能な範囲でGPU residentに保つ。
- 3成分GMM fittingは200,000 sample以下で計算時間が支配的でなく、CPU/GPU backend間のモデル差を避けるため、`sklearn.mixture.GaussianMixture` を共通使用する。
- VRAM予測には入力、背景面、補正画像、MIP、temporary workspaceと安全係数を含める。free VRAMが不足する場合は、Retina開始前にCPU backendへfallbackする。
- CUDA out-of-memory時は同一RetinaのGPU一時出力を破棄し、1回だけCPU backendでRetinaを再実行する。完成済みRetinaには影響させない。

GPU backendの科学的同等性:

- CPU/scikit-imageをreference backendとする。
- 固定合成画像でCPUとGPUの背景面、normalized MIP、GMM入力値、閾値、positive mask、面積、合計輝度を比較する。
- 背景面およびMIPが規定float toleranceを外れる、またはpositive maskが一致しないGPU構成は自動検証を不合格とし、CPU backendへfallbackする。
- backend、GPU名、driver、CUDA、CuPy、cuCIM、VRAM、worker数、fallback理由を `run_config.json` とRetina JSONへ保存する。
- Intel、AMD、Apple GPUは、同一rolling-ball実装と自動同等性試験を満たすbackendがない限りCPU fallbackとする。GPUを検出しただけで異なる近似アルゴリズムへ置換しない。

## 3. 解析データフロー

Retinaごとに以下を実行する。

1. 保存済みの各Z層の有効Retina ROIとsmoothed IB4 maskを読み込む。
2. 有効Retina ROIは全Z層のintersection、2D IB4 unionは全Z層smoothed maskのlogical ORとする。
3. 各Z層ch01に100 µm rolling-ball背景補正を適用する。
4. 補正済みch01の各画素について全Z層のmaximumを取り、rolling-ball normalized MIPを作る。
5. `有効Retina ROI ∩ 2D IB4 union` 内のnormalized MIP値だけを抽出する。
6. GMM fitting用に `log1p(intensity)` 変換を行う。表示・定量値は元の補正後線形強度へ逆変換した単位で保持する。
7. Retinaごとに3成分GMMをfitし、平均値の小さい順にlow、middle、strongと割り当てる。
8. middle成分とstrong成分の重み付きGaussian確率密度が交差する、両平均間の点をFOXO1陽性閾値とする。
9. 線形強度へ逆変換した閾値以上、かつ2D IB4 union内の画素をFOXO1陽性とする。
10. Retina別出力と全Retina集約CSVを原子的に保存・検証する。

## 4. GMM fittingとQC

- 実装: `sklearn.mixture.GaussianMixture`
- 成分数: 3固定
- covariance: `full`
- 初期化反復: `n_init=5`
- 最大反復: `max_iter=500`
- 正則化: `reg_covar=1e-6`
- random seed: 17固定
- fit sample上限: 200,000 pixel/Retina。上限超過時はRetina IDから決定論的seedを作り、無作為抽出する。
- 全pixelのヒストグラムと定量はsamplingせず、2D IB4 union内の全有効pixelをタイル処理する。
- GMM非収束、成分平均の順序不良、middle–strong交点が両平均間にない場合は、そのRetinaを失敗として記録し、閾値を黙って代替しない。
- component mean、variance、weight、BIC、収束、反復数、sample数、閾値をJSONと集約CSVへ保存する。

## 5. 定量値

主要評価値:

- `foxo1_positive_area_um2`: FOXO1陽性pixel数 × pixel面積
- `foxo1_positive_integrated_intensity`: FOXO1陽性pixelのrolling-ball補正後MIP強度の総和

副次評価値:

- `foxo1_positive_pixel_count`
- `foxo1_positive_ib4_fraction`: FOXO1陽性pixel数 / 有効2D IB4 union pixel数
- `foxo1_positive_mean_intensity`
- `foxo1_positive_median_intensity`
- `foxo1_positive_maximum_intensity`
- `foxo1_threshold`
- `ib4_union_area_um2`
- `ib4_union_pixel_count`

現行の単一中央値に基づく `background_intensity`、`corrected_mean`、`corrected_integrated` は新方式の主要評価値から除外する。旧出力は監査目的で保持し、新定量には混在させない。

## 6. Retina別出力

新しい出力rootは、現行結果を上書きしないよう次とする。

`foxo1_rolling_ball_gmm_quantification/`

各Retinaに以下を保存する。

- `<retina>_smooth_IB4_union_2D_mask.tif`: uint8、0/255
- `<retina>_FOXO1_rolling_ball_normalized_max_projection.tif`: float32
- `<retina>_FOXO1_positive_mask.tif`: uint8、0/255
- `<retina>_FOXO1_GMM_histogram.png`: 線形強度ヒストグラム、log1p-GMM曲線、閾値
- `<retina>_FOXO1_GMM_histogram.csv`: bin、count、relative frequency、各GMM曲線
- `<retina>_FOXO1_GMM_histogram.json`: GMM、閾値、bin、provenance
- `<retina>_FOXO1_IB4_union_QC.png`: normalized MIP、IB4 union、FOXO1陽性maskのoverlay
- `<retina>_quantification.json`
- `checksums.sha256`
- `SUCCESS`

集約出力:

- `retina_summary.csv`
- `run_config.json`
- `input_checksums.csv`
- `run_state.json`
- `SHA256SUMS.txt`

## 7. Browser表示

- 現在の「Generate 2D IB4 union and quantify FOXO1」操作を新方式へ切り替える。
- 説明文に「100 µm rolling-ball per Z、maximum projection、per-Retina 3-component GMM」を表示する。
- 進捗には縮小背景画像作成、rolling-ball、背景面拡大、Z-MIP更新、GMM fitting、histogram、positive mask、定量、checksumを表示する。
- 進捗に検出hardware、選択backend、CPU/Z worker数、rolling-ball thread数、利用可能RAM/VRAM、GPU fallback理由を表示する。
- 結果表の主要列をFOXO1陽性面積とFOXO1陽性合計輝度値に変更する。
- Retina別GMM histogramとQC PNGをBrowser galleryから開けるようにする。
- 既存annotations、IB4 GMM結果、smoothed IB4 masksは読み取り専用とし、上書きしない。

## 8. 原子性・再開・互換性

- Retina出力は `.work/<retina>` へ作成し、全artifactの再読込・checksum検証後に `retinas/<retina>` へ原子的に移動する。
- `SUCCESS`、input hash、config hashが一致するRetinaは再利用する。
- rolling-ball半径、縮小規則、package version、GMM設定のいずれかが変わればconfig hashが変わる。
- 中断時は完成済みRetinaだけを再利用し、処理途中Retinaを再計算する。
- 旧 `foxo1_ib4_union_quantification` は削除・変更しない。

## 9. テストと受入基準

- 合成勾配背景に埋め込んだ既知spotについて、rolling-ball後に背景勾配が低下しspot強度が保持される。
- 100 µmがcalibrationに応じて正しいpixel半径へ変換される。
- 半径100 px超で縮小係数8、最小値縮小、双線形拡大が使用される。
- ROI外の暗値がROI境界の背景推定を引き下げない。
- Zごとの補正後にMIPが行われることを確認する。
- 3成分GMMが平均順に並び、middle–strong境界を閾値にする。
- FOXO1陽性面積と合計輝度値を既知配列から正確に再現する。
- PNG/CSV/JSONのヒストグラムが同じbin、GMM、閾値を共有する。
- 旧出力とannotationsがbyte単位で不変である。
- Browser APIの進捗が長時間工程でも更新される。
- hardware検出に基づいて安全なCPU/Z worker数が選択され、メモリ不足時に並列度が下がる。
- CUDA/cuCIM利用可能時はGPU backendを選択し、CPU referenceとの同等性試験に合格する。
- CUDA/cuCIM非搭載、VRAM不足、同等性試験不合格、GPU OOM時にCPU backendへ安全にfallbackする。
- 全既存テストと新規テストが合格する。

## 10. 使用パッケージと引用

論文Methodsでは、少なくともrolling-ball原著、scikit-image、scikit-learnを引用する。必要に応じてNumPy、SciPy、ImageJの高速化設計も引用する。

1. Sternberg SR. Biomedical Image Processing. *Computer*. 1983;16(1):22–34. doi:10.1109/MC.1983.1654163.
2. van der Walt S, Schönberger JL, Nunez-Iglesias J, et al. scikit-image: image processing in Python. *PeerJ*. 2014;2:e453. doi:10.7717/peerj.453.
3. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python. *J Mach Learn Res*. 2011;12:2825–2830.
4. Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy. *Nature*. 2020;585:357–362. doi:10.1038/s41586-020-2649-2.
5. Virtanen P, Gommers R, Oliphant TE, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat Methods*. 2020;17:261–272. doi:10.1038/s41592-019-0686-2.
6. Schneider CA, Rasband WS, Eliceiri KW. NIH Image to ImageJ: 25 years of image analysis. *Nat Methods*. 2012;9:671–675. doi:10.1038/nmeth.2089.

公式実装資料:

- scikit-image rolling-ball documentation: https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_rolling_ball.html
- ImageJ `BackgroundSubtracter` source: https://imagej.net/ij/developer/source/ij/plugin/filter/BackgroundSubtracter.java.html
- ImageJ intensity processing guide: https://imagej.github.io/imaging/image-intensity-processing
- NVIDIA cuCIM rolling-ball API: https://docs.rapids.ai/api/cucim/stable/api/

## 11. 日本語Documentation成果物

実装時に `docs/ja/11_FOXO1_RollingBall_GMM定量.md` を追加し、次を含める。

- Browserからの実行手順
- 現在のシステム構成とデータフロー
- 各アルゴリズム、関数、packageの役割
- CPU、RAM、GPUの自動検出、backend選択、fallback規則
- 100 µm半径と高速化の定義
- GMMとFOXO1陽性閾値の定義
- 全出力ファイルの意味
- QC画像とhistogramの読み方
- 論文Methods記載例
- 引用文献とsoftware versionの報告方法
- 現方式の限界（rolling-ballによる広域真シグナル除去、GMM成分の生物学的同一性を直接証明しないこと）
