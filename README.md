# Confidence-guided mammogram cropping with and without explicit detector confidence

Code companion to a manuscript under preparation. Version 1.0 (2026-12-20).

## Scope

This is a code-only release, not a redistribution of OMAMA-DB or DeepSight. It contains selected methods from the research scripts archive (ENSET06 and ENSET09) and synthetic tests. No individual data, model weights, predictions, released identifiers, fold assignments, aggregate CSV/JSON results, or manuscript are included. The exact original dataset release and the provenance of the detector checkpoint are unresolved. The source database can be obtained from its provider, subject to applicable conditions: https://fly.cs.umb.edu/omama/ and https://mpsych.org/omama/. Dataset article: https://doi.org/10.1117/1.JMI.13.6.062205.

* `crop_rules.py`: the actual four-arm scale and band-selection logic and local crop routine.
* `model_components.py`: selected historical ENSET06 components, including the network, widening operation, focal loss, transforms and test-time averaging. Build with `DualModel(False)` then call `add_band_inputs(model)` before forwarding a band tensor. The original training harness, data loader, checkpoint bindings and full training environment are not included. The module was syntax checked, not executed in the release environment (the historical GPU libraries are not installed there).
* `statistical_core.py`: original ENSET09 array-based statistical routines, with the original 100-trial synthetic AUC/ROC self-test. Study inputs are not supplied.
* `validate.py`: original aggregate consistency script. It needs authorised `index.json`, `results.json`, and the `tables/` directory alongside it. These are deliberately not part of this release.
* `weighted_example.py`, `test_crop_rules.py`: synthetic examples.

The released excerpts preserve the mathematical operations from the archived source; imports, module boundaries, and a model adaptation wrapper are supplied for inspection. This does not reproduce the original training or bootstrap intervals without the missing inputs.

## Run synthetic checks

Python 3.11, NumPy and scikit-learn. Install versions in `requirements-statistics.txt` in an isolated environment.

```sh
python -B test_crop_rules.py
python -I -B statistical_core.py
python -I -B weighted_example.py
```

The historical model environment used PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA 12.1, OpenCV 4.10.0 and NumPy 1.26.4. The PyTorch/torchvision pretrained parameters and upstream libraries have their own terms.

## Licence

MIT applies solely to the original code and accompanying code documentation released here. It does not license any dataset, DeepSight output, third-party library, checkpoint, manuscript, figure, or unpublished aggregate results. This is research code, not validated clinical software.
