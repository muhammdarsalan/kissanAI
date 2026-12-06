# Project notes: results and decisions

## Model and data
- Model: MobileNetV3-Large (timm, ImageNet-pretrained), 224 px, 17 classes (tomato, potato, maize).
- Training: two phases (head 3 epochs, fine-tune 7), class-weighted loss, best epoch chosen by validation macro-F1.
- Split: PlantVillage split by leaf (own grouping, because the official leaf map covers no corn). Corn groups come from a proxy (source prefix + photo-number buckets of 50; 91.7% of mapped leaf groups stayed together in validation), so some corn leakage is possible.
- Version 1 adds PlantDoc train images (1,219 kept, 14 near-duplicates of test images dropped, repeated x5).
- Version 2 adds FieldPlant leaf crops split by original photo (train/val/test, repeated x3) on top of version 1 data.

## Results
| Model | Lab val | PlantDoc test (111) | FieldPlant held-out test (92) |
|---|---|---|---|
| Original (PlantVillage only) | 97.8% | 27.0% | 19.6% |
| v1 (+ PlantDoc train) | 97.9% | 44.1% (about 35-53%) | 35.9% |
| v2 (+ FieldPlant train) | 97.6% | 50.5% (about 41-60%) | 91.3% |

- v1 vs original on PlantDoc: 28 images fixed, 9 broken, McNemar exact p = 0.0026, +17.1 points (95% bootstrap CI +7.2 to +27.0).
- The FieldPlant held-out test has only 3 classes (corn rust 68%, corn healthy 83% on 6 images, tomato healthy 100% on 64 images). Gray leaf spot and tomato mosaic have no held-out FieldPlant images. Same plantations as training, so this is an in-domain result.
- An earlier test on all 553 FieldPlant crops gave 41.2% (original) and 40.5% (v1). It is superseded because those photos are now partly used for training.

## Confidence and crop selection (v1, PlantDoc test)
- Confidence became informative after fine-tuning: 65.1% accuracy on kept predictions at 0.95 (39% coverage), flat 28% before.
- Crop identified correctly by the model alone: 92.8% (was 82%). Accuracy within the right crop: 47.6%.
- Farmer selects the crop: top-1 45.9% (about 37-55%), correct disease in top 3: 88.3% (about 81-93%).
- Design decision: the app shows the top 3 candidates for the selected crop plus an expert-confirmation note. It never presents one confident diagnosis.

## Known problems
- Unknown-crop rejection got worse with field training: for v2, 59% of unknown leaves rejected at confidence 0.90 (about 80% for the original model). Fix: an "other crop" class or an out-of-distribution score.
- Remaining weak spots: Northern leaf blight vs Gray leaf spot, potato early vs late blight, tomato mosaic virus.
- PlantDoc test is tiny and noisy and has been used several times: do not tune against it.
- No field images for corn healthy (PlantDoc), potato healthy, spider mites, Target Spot.
- Healthy leaves in field photos are sometimes called diseases (for example healthy tomato read as Leaf Mold or Late blight).
