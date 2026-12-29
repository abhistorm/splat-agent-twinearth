# TwinEarth.ai low light: 10 models + advanced multimodel + live LLM orchestrator

Date: 29 December 2026. Author: Abhinav Gupta.

## Honest headline
Ten different models were built from scratch and compared, then combined
into a multimodel stacking ensemble with a live LLM orchestrator layer.
All accuracy numbers below are on SYNTHETIC simulated data only. No real
plant capture and no COLMAP run happened today, so these numbers prove
the model code and architecture work, they do not prove NIR helps our
camera. That proof still needs the real capture Sir asked for.

## Task the models solve
Given capture conditions (light level, halogen or LED, route RGB / NIR /
RGB+NIR, texture, overlap, blur, view count, RGB and NIR signal quality),
predict whether the route will recover camera poses and a usable dense
point cloud. 6,000 synthetic samples, 3,600 train, 1,200 validation,
1,200 test. Test positive rate 65 percent, so a lazy always yes model
would score 65 percent accuracy. Every model below beats that except
the KMeans regime classifier at the default threshold.

## Results, synthetic test set
| Model | Accuracy | Balanced acc | F1 | AUC | Log loss |
|---|---|---|---|---|---|
| 01 Logistic Regression | 80.17% | 77.71% | 84.92% | 0.867 | 0.430 |
| 02 Ridge Classifier | 80.00% | 77.36% | 84.85% | 0.861 | 0.450 |
| 03 Gaussian Naive Bayes | 78.58% | 78.31% | 82.79% | 0.852 | 0.698 |
| 04 kNN k=21 | 79.50% | 77.03% | 84.39% | 0.856 | 0.554 |
| 05 Decision Tree | 78.75% | 76.40% | 83.75% | 0.839 | 0.644 |
| 06 Random Forest 60 trees | 80.25% | 78.16% | 84.86% | 0.861 | 0.442 |
| 07 Gradient Boosting | 79.33% | 77.23% | 84.12% | 0.860 | 0.459 |
| 08 MLP Neural Net 32 hidden | 78.58% | 76.27% | 83.60% | 0.857 | 0.447 |
| 09 RBF Kernel Ridge | 79.58% | 77.15% | 84.44% | 0.865 | 0.449 |
| 10 KMeans Regime Classifier | 68.75% | 56.02% | 80.38% | 0.844 | 0.559 |
| MULTIMODEL Stacking 10 models | 79.83% | 77.56% | 84.59% | 0.869 | 0.433 |
| MULTIMODEL Soft Vote 10 models | 80.00% | 78.13% | 84.58% | 0.869 | 0.437 |

Reading honestly: Random Forest has the best raw accuracy, Logistic
Regression the best F1 and log loss, and the multimodel ensemble has
the best AUC, meaning it ranks good and bad routes most reliably, which
is what route selection needs. The ensemble does not beat every single
model on every metric, and this report does not claim it does. KMeans
ranks well (AUC 0.844) but its default threshold is poor, a known
calibration weakness kept visible instead of hidden.

## Advanced multimodel architecture
Capture RGB, NIR and RGB+NIR with no brightening. Capture conditions go
to 10 diverse models: linear, probabilistic, instance based, tree,
forest, boosting, neural, kernel and clustering families, so they fail
in different ways. A stacking meta model trained only on validation
predictions combines them, soft vote is kept as a check, and the output
is recommended route plus confidence. COLMAP then runs that route and
only point cloud metrics judge the result: pose recovery, dense points,
Chamfer, RMSE, precision, recall and F score. No rendering metrics.

## Live LLM orchestrator
`llm_orchestrator.py` adds the LLM layer Sir asked for. The models
decide, the LLM explains the decision in plain words, plans the next
capture or retry, and drafts the update. It is guarded: it must use
only context numbers, must call synthetic numbers synthetic, and cannot
override point cloud metrics. It uses the free keyless Pollinations
endpoint already present in TwinEarth.ai, with a deterministic rules
fallback. Honest test today: the endpoint did not answer and the rules
fallback replied, source rules, so a live LLM reply is NOT verified
yet. The code is ready and the fallback works, live status must be
rechecked before claiming it on the website.

## How advanced is it
Advanced prototype architecture: multimodel ensemble, stacking,
confidence routing, guarded LLM orchestration and point cloud only
evaluation is a genuinely advanced design, well beyond a single model
demo. It is not yet advanced experimental proof, because real capture
data has not replaced the synthetic simulation. Next step that makes
it truly advanced: one real RGB+NIR plant capture at two or three
light levels under halogen and LED, COLMAP per route, same metrics,
then retrain the 10 models on real outcomes.

## Photos
Image 1 accuracy of all 10 models plus multimodel. Image 2 F1 against
log loss. Image 3 synthetic route success by light level, halogen.
Image 4 multimodel plus LLM architecture. Image 5 honest advance level.
Every photo is labelled synthetic where numbers appear.
