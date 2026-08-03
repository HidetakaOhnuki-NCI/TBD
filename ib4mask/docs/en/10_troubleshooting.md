# 10 Troubleshooting

## Progress remains at 0% / MemoryError

Stop large-image processing in the Browser and use `ib4-mask nuclei-plan` with a per-Retina Slurm array. The portable worker does not concatenate all pixels into a single large float64 array. For an OOM failure, increase memory only for the failed index.

## The Browser does not start

Avoid option strings containing full-width characters (for example, a full-width `w`) and check the exact options with `ib4-mask annotate --help`. Do not launch the Browser on a remote HPC system; return the final bundle to Windows instead.

## The bundle does not become ready

Review the `not_found`, `partial`, or `incompatible` state and accompanying details from `ib4-mask nuclei-bundle-check <PATH>`. Do not begin review unless all tasks are READY and the project, configuration, and manifest hashes, candidate CSV files, and per-Retina masks and QC outputs are consistent.

## Checksum mismatch

Stop the analysis or import. Recheck the Globus source and destination, file counts, and byte counts, and retransfer only the mismatched files. Do not mix them with old partial output.

## Slurm failure

Check `squeue` no more often than once every 120 seconds. After completion, use `sacct` and the logs to classify OOM, walltime, and I/O failures, then rerun only the failed indexes. Do not paste credentials or personal paths into logs or issues.

## Concern that annotations may be lost

The nucleus-candidate plan, worker, and finalize stages do not update the original annotations. `--force` is limited to replacing a portable task or final bundle. Even so, save a project backup and checksums before beginning the operation.
