1 Abstract: corpus, model, frozen tau, test BPCER/APCER/APCER3D (results/metrics.json)
2 Introduction: liveness vs recognition, RQ1-RQ3
3 Related work (1 page): ISO 30107-3, Replay-Attack, CASIA-FASD, 3DMAD, WMCA, two-stream/auxiliary CNNs + 4 more papers (2 on 3D/silicone masks); gap = one model, one frozen tau, separate 3D-mask APCER
4 Data: python -m src.data --counts (counts by split and type, 3D-mask test count), subject-disjoint rule, caps used, CelebA-Spoof masks are paper-style
5 Method: model.table(net) + breakdown (ref: conv 23584, w 12544, b 1 = 36129; deep: printed by run.py), val comparison from run.py --compare, BCE, Adam lr, patience 10 on val ACER, tau rule
6 Experiments: run.py --table, results/error_curve.png, per_group rows (print, replay, paper_cut_mask, mask_3d), RQ1 RQ2
7 Discussion: results/gradcam_*.png + error_frames.csv (RQ3), what a low ACER hides if masks are rare
8 Limitations: low-fidelity masks, single corpus, false reject vs false accept harm
9 References
