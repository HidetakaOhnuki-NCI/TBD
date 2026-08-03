# 06 Return Results to Windows

Run the following checks on the HPC system.

```bash
ib4-mask nuclei-bundle-check "${PROJECT_ROOT}/run/final/endothelial_nuclei"
find "${PROJECT_ROOT}/run/final/endothelial_nuclei" -type f -print0 | sort -z | xargs -0 sha256sum > "${PROJECT_ROOT}/run/final/endothelial_nuclei.sha256"
```

Return these two items to the Windows project with Globus:

- The complete `run/final/endothelial_nuclei/` directory
- `run/final/endothelial_nuclei.sha256`

On Windows, confirm that the transfer task succeeded, verify the file count and total byte count, and compare checksums. Do not overwrite annotations in the existing Browser project. First receive the files into a separate directory; after validation, place them atomically in the designated project location. Do not begin review if the bundle is reported as `partial` or `incompatible`.
