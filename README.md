# Face liveness detection with 3D-mask rejection (CSE425)

Small CNN live/attack detector on CelebA-Spoof. Threshold is chosen on validation (min ACER), frozen, and test is scored once. APCER3D is reported separately.

## setup
    pip install -r requirements.txt
    data/CelebA_Spoof/{Data,metas}   (set CS_ROOT if elsewhere)

## run
    python -m src.data --probe      check the dataset layout and label format
    python -m src.data --build      crop faces to 112x112 and cache them (data/cache)
    python -m src.data --counts     counts by split and attack type
    python run.py --val-only --arch ref     train on train, log validation ACER only (test untouched)
    python run.py --val-only --arch deep    same for the deeper net; python run.py --compare prints both
    python run.py --arch deep               final: train, freeze tau, score test once, write results/metrics.json
    python src/gradcam.py           4 rejected live faces + 4 accepted 3D masks
    python run.py --table           reprint the test table from results/metrics.json

## tests (synthetic data, no dataset needed)
    python tests/test_data.py && python tests/test_eval.py && python tests/test_train.py && python tests/smoke.py && python tests/test_gradcam.py

## notes
- splits are by subject; asserted disjoint. val is a 10% subject holdout of the official train list
- CelebA-Spoof is research-only: images and crops are not committed (data/ is gitignored)
- model choice (ref vs deep, seeds) is made on validation ACER only; test is scored once for the chosen model
- default caps: train live 40000 / each attack type 5000, val 6000 / 600, test uncapped; 3D masks are always kept whole
- env knobs: CS_ROOT CS_META CS_CACHE CS_OUT CS_SEED CS_CAPL_* CS_CAPA_* CS_RESPLIT
