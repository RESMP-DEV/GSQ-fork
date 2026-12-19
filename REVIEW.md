<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/GSQ-fork

## What matters

- A change under `src/quantization/gumbel_quantizer_*.py` keeps the symmetric, group-wise scalar format that drops into existing INT kernels and GGUF K-Quant stacks without changes.
- A change to `src.config.load_config` keeps strict validation: an unknown top-level section or an unknown key within a section raises an error.
- A change to `save_model.py` keeps the per-layer shards merged into a HuggingFace checkpoint with a `compressed-tensors` quantization config for vLLM auto-detection.
- A change to `scripts/_common.sh` keeps `GSQ_RUNTIME` exported before Python, so `${GSQ_RUNTIME}/...` placeholders in YAML resolve.

## Blocking

- A change that makes `load_config` accept an unknown top-level section or an unknown key.
- A change that writes a checkpoint without the `compressed-tensors` quantization config.
- A change that removes the `GSQ_RUNTIME` export from `scripts/_common.sh`.

## Accepted

- Accepted: vLLM serving and lm-eval require Hopper or Ampere (sm >= 80); on Ada the missing Marlin kernel is a vLLM-upstream gap, not a GSQ one (`README.md`).
- Accepted: `scripts/serve_model.sh` auto-clamps `TP_SIZE` to the largest valid value and logs a warning; `TP_SIZE_FORCE=1` skips the clamp (`README.md`).

## Severity calibration

- **critical:** A checkpoint that silently carries the wrong bit width or a stale calibration artifact.
- **high:** The strict config contract, the symmetric scalar format, or the `compressed-tensors` handoff is broken.
- **medium:** A missing smoke run, setup verification, or test under `tests/` for the changed path.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `SMOKE_TEST=1 bash scripts/run.sh` passes as the 2-layer smoke test, with its exit code in the PR body.
- `bash scripts/verify_setup.sh` passes.

<!-- Tool settings live in .openrabbit.yaml under reviews.tools, never in this file. -->
