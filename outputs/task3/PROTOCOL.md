# Task 3 protocol (written before the final test scoring)
- Design choices made by 5-fold stratified CV (fold seed 1) on the 400 train+validation segments. Full log, including losers: `selection_cv_log.txt`.
- Rule: highest mean CV macro-F1. Locked: GCN, rich window features, similarity edges (k=3), 2 layers, hidden 64, dropout 0.3, 150 epochs, AdamW, 3-seed ensemble (0,1,2).
- Final: train on all 400, score the 100 test segments once. Compared with the Task 2 Random Forest and with Random Forest / SVM given the same new features.
- Ablations use CV on the 400 only, never test.
- Confirmation CV uses new fold seeds (2, 3, 4).
- Limits: (1) Task 2 already scored other models on these test segments, so the test set is not completely unseen by the project, although no Task 3 choice used it. (2) The winning CV score is slightly optimistic because it is the maximum of 12 GCN settings. (3) Segment-level split; Bonn has no patient IDs. (4) With 5 folds the smallest possible two-sided Wilcoxon p is 0.0625, so one-sided is reported as well.
