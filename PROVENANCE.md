# Source and attribution

This project consolidates and extends two MIT-licensed tools originally
published in the CarrotReef AI Algorithms & Infrastructure repository.
The public main source files were verified by GitHub blob SHA before
integration:

- [Experiment Audit](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/tools/experiment-audit/scripts/audit.py)
  — blob `ef81a9e19479baaed5356b8575f0b592a1d85636`.
  Adapted row-validation and OOF probability/coverage checks.
- [Fold Manifest Check](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/tools/fold-manifest-check/fold_manifest_check.py)
  — blob `c04df5b7fd3a6185f76164763d78d33b451e5714`.
  Adapted canonical JSON-lines hashing and independent source inventory validation.
- Original MIT license blob `65811e5955ef10f46caa14f579c38f052e482a89`,
  preserved unchanged in [LICENSE](LICENSE).

The unified protocol locks ordered classes as well as data and folds, and
checks independent source coverage, lock drift and OOF constraints in one CLI
invocation. The independent submission gate adds explicit ordered output columns, strict/permissive ID ordering and probability checks against a reference inventory. Package/API, tests, fixture and CI configuration were developed
with AI assistance; fixtures are newly written synthetic examples. No external
dataset or model is distributed with this package. Python standard library
only at runtime; setuptools is a build dependency.
