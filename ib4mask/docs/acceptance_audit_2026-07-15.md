# Portable HPC nucleus preparation acceptance audit

Date: 2026-07-15

Software: `ib4mask 0.3.0.dev0`

Local audit evidence through: `2faaaf4`

## Acceptance criteria

| # | Criterion | Evidence | Status |
|---|---|---|---|
| 1 | Synthetic plan, independently ordered Linux workers, finalize | `tests/test_synthetic_end_to_end.py` proves both worker orders; a fresh Windows acceptance run processed indices 1 then 0 and finalized `ready`. Linux execution awaits the external host gate. | Partial |
| 2 | Final bundle copied to Windows opens for Browser review | `tests/test_nucleus_readiness.py`, `tests/test_cli_browser_nuclei.py`, and Browser API tests validate a Windows bundle and review-only state. | Pass |
| 3 | Failed worker reruns alone | Fresh acceptance run skipped a valid index, rejected a corrupted index, then repaired only index 0 with `--force`. Worker resume/collision tests also pass. | Pass |
| 4 | Finalize rejects partial, mismatched, and corrupt outputs with details | Fresh checksum corruption produced exit 1, named the Retina and mismatched artifact, and emitted no final `READY`; finalizer regression tests cover all failure states. | Pass |
| 5 | Annotations and original IB4 masks remain byte-identical | Fresh acceptance run compared SHA-256 for all 10 synthetic `project_inputs` files before and after plan/worker/finalize; no differences. Preservation tests cover copied project fixtures and Browser readiness. | Pass |
| 6 | Locked Linux and Apptainer environments pass self-check and synthetic workflow | Python 3.12 Windows hash lock, clean wheel install, self-check, and synthetic E2E passed. Linux lock/Apptainer execution is blocked by the external host gate below. | Partial |
| 7 | Public release contains no experimental/private material | `python scripts/check_public_release.py .` returned zero findings after fresh wheel/sdist build; scanner regression tests passed. | Pass |
| 8 | Japanese transfer documentation is complete | `tests/test_documentation_contract.py` verifies required/move/do-not-move lists, channels, metadata, annotations, masks, GMM, Globus, checksum, and returned bundle. | Pass |
| 9 | Browser cannot start preparation or submit HPC work | Browser tests verify status-only readiness, disabled review until `ready`, and a non-existent preparation endpoint; no submission endpoint exists. | Pass |

## Fresh local verification evidence

- `python -m compileall -q src examples scripts`: exit 0.
- Full test suite: `341 passed`.
- JavaScript syntax: both Browser files passed bundled Node `--check`.
- Synthetic corruption/resume/preservation acceptance: `ACCEPTANCE_OK`, corrupt finalize exit 1, 10 source artifacts preserved.
- Latest sdist/wheel build: exit 0.
- Clean Python 3.12 wheel environment: `self-check` status `ok`; two-Retina E2E bundle state `ready`.
- Public release scan after artifact build: zero findings.
- Artifact-content regression verifies that credentials inside a wheel are detected; this was added in `2faaaf4` after the initial audit draft.

## External host blocker

Biowulf authentication succeeded, but the non-interactive login shell exited while automatically loading `rapids-singlecell/0.10.4`, which is prohibited on the login node. The remote command therefore stopped before extraction or `sbatch`; no compute job was submitted. Per the access rule, no alternative login method or retry was attempted.

After the shell-startup module issue is corrected by the user, submit `hpc/biowulf/verify_release_job.sh` from the staged source. The job performs Linux `bash -n`, loads Apptainer on a compute node, uses the approved remote builder, runs `%test`, executes the synthetic workflow, and prints the SIF SHA-256. The remote builder also requires a previously configured user token. Until fresh output exists, criteria 1 and 6 and the overall specification remain not fully implemented.

## Publication blockers (not software failures)

- Institutional/collaborator approval of BSD-3-Clause.
- Confirmation or correction of author and copyright metadata.
- Correction of the repository Git author email and an explicitly approved history rewrite: existing commits contain a malformed API-error string as the email address. No history rewrite has been performed.
- Approved GitHub URL and release version.
- Optional Zenodo DOI after separately authorized publication.
