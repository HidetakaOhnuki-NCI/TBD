# Public release checklist

No publication, GitHub push, GitHub Release, or Zenodo deposit is authorized by completing this checklist.

## Required software gates

- [ ] `python -m compileall -q src examples scripts` passes.
- [ ] Full pytest, JavaScript syntax, and Linux shell syntax pass.
- [ ] `python scripts/check_public_release.py .` reports zero findings.
- [ ] Wheel clean-install, `ib4-mask self-check`, and synthetic E2E pass.
- [ ] Linux hashed lock installs on the target host.
- [ ] Apptainer `%test` and synthetic E2E pass; SIF SHA-256 is recorded.
- [ ] Source archive and wheel contain no experimental images, project outputs, credentials, private paths, or treatment/sample-bearing filenames.

## Explicit human approval gates

- [ ] Institutional and collaborator permission to use MIT is confirmed.
- [ ] Copyright holder and author metadata (`Hidetaka Ohnuki`) are confirmed or corrected.
- [ ] Git `user.email` is corrected; malformed historical author emails are rewritten only after explicit approval and before publication.
- [ ] Repository name and real GitHub URL are approved and added.
- [ ] Release version and release date are approved.
- [ ] Zenodo DOI is created only after repository publication is separately authorized.
- [ ] Methods limitations and human/ML review separation are approved for the manuscript.

Any unchecked human gate is a release blocker, not a software-test failure.
