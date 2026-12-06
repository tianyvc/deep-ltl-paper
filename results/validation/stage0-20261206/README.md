# Stage 0 recovery record

Date: 2026-12-06

## Scope

- Base commit: `c746a9f470d92c4d9e3ed4d6b07e28626e86ad7b`.
- Restored missing tracked files from Git objects.
- Restored the current ISJ and PAKDD source exports from the verified November 8 archives.
- Preserved the existing modification of `scripts/build_paper_versions.py`.
- Restored 14 historical checkpoints and their configuration, vocabulary, metrics, and progress files from the sibling archive. These are historical diagnostics, not paper-performance evidence.

## Environment

All project checks ran remotely in conda environment `wty_LTL`.

- Python 3.10.18
- PyTorch 2.5.1+cu124
- torch-geometric 2.6.1
- Gymnasium 0.28.1
- MuJoCo 2.3.3
- CUDA available on four RTX 4090 devices
- OpenJDK available
- Rabinizer executable present

The missing setuptools resource `Lorem ipsum.txt` was restored from the matching upstream setuptools 80.9.0 source and verified against the conda metadata SHA256. No package was installed, upgraded, or downgraded. `pip check` still reports the pre-existing `safety-gymnasium` versus `pygame` version mismatch.

## Checks

- Curriculum transition test: passed.
- TLT curriculum contract test: passed.
- Paper task and automaton mapping test: passed.
- Upstream compatibility check: passed.
- Runtime matrix: 9/9 micro-training runs passed with finite checkpoints.
- New and archived PointLtl2 `hv_track` checkpoints each completed three finite diagnostic episodes.
- Long paper build: 13 pages.
- ISJ build: 8 pages, extracted text matched delivered PDF.
- PAKDD build: 12 pages, extracted text matched delivered PDF.

Detailed outputs are in `checks.json`, `runtime.json`, `mapping.json`, `upstream.json`, `evaluations.json`, and `paper-build.json`.

## Git index note

The original `.git/index` was zero bytes. A valid 139136-byte index was rebuilt and verified against `HEAD^{tree}`. The remote checkout can use it successfully. The Windows CloudFolder mount intermittently presents the same file as a zero-byte placeholder after synchronization, so Git commands should currently run through `cf.exe run` or with `GIT_INDEX_FILE` pointing to the verified rebuilt index. No commit, push, or force operation was performed.
