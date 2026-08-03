# 04 Slurmジョブ投入

> [英語正式版 / English version (authoritative)](../en/04_submit_slurm_jobs.md)

まずlogin nodeで計画だけを作ります。画像処理はまだ始まりません。

```bash
export PROJECT_ROOT="$(pwd)"
export IB4MASK_IMAGE="${PROJECT_ROOT}/ib4mask-0.3.0.dev0.sif"
ib4-mask nuclei-plan \
  --input "${PROJECT_ROOT}/transfer/images" \
  --metadata "${PROJECT_ROOT}/transfer/metadata" \
  --project-inputs "${PROJECT_ROOT}/transfer/project_inputs" \
  --run-dir "${PROJECT_ROOT}/run"
ib4-mask manifest-info --manifest "${PROJECT_ROOT}/run/manifest.json" --field task_count
```

Biowulf例は環境変数を渡して実行します。

Apptainer build前に、ローカルで`python -m build`を実行し、`dist/ib4mask-0.3.0.dev0-py3-none-any.whl`をsourceと一緒にstagingしてください。`verify_release_job.sh`はwheelがなければ処理を開始せず、明示的に失敗します。

```bash
export RUN_DIR="${PROJECT_ROOT}/run"
bash hpc/biowulf/submit_example.sh
```

scriptはRetinaごとのSlurm array（既定同時実行10、2 CPU、12 GB、lscratch 40 GB、6時間）を投入し、`afterany`依存のfinalize jobを続けます。`afterany`はworker失敗時にもvalidatorを起動させ、欠損indexを明示させるためです。実データの大きさに合わせて`--mem`、`--time`、同時実行数を変更し、job IDと設定を解析記録へ残してください。

状態確認は` squeue `を使い、120秒より短い間隔でpollしません。login nodeで画像解析本体を直接実行しないでください。
