# Apptainer image

Build the wheel and image from the repository root with `containers/build.sh`. The definition pins the official Python 3.12.13 slim-bookworm index digest and installs the generated Linux hash lock before installing the wheel with `--no-deps`.

Run `containers/verify_container.sh` on an Apptainer-capable Linux host. It performs the package self-check, runs the deterministic synthetic workflow, and prints the image SHA-256 for provenance.

The lock files are mechanically generated with `uv pip compile --generate-hashes` for the named Python 3.12 target platform. The Windows lock is clean-install tested on native Windows. The Linux lock and container must be clean-installed and verified on an Apptainer-capable Linux host before release; record that host and image hash.
