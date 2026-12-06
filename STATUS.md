# Status (updated 2026-12-06)

## Where the project is
Stage 1 (leaf-disease CNN) is finished enough to build on. Stages 2-5 have not started.

| Part | State |
|---|---|
| Leaf-disease CNN (MobileNetV3-Large, 17 classes: tomato, potato, maize) | Done: v2 trained and evaluated |
| Field-image evaluation (PlantDoc, FieldPlant) | Done |
| Random Forest crop and fertilizer models, rebuilt from scratch | Not started |
| Advisory layer (guide library, retrieval, English and Urdu, expert fallback) | Not started |
| Chat interface and Streamlit app (crop selector, top-3, Grad-CAM) | Not started |
| Wheat and more KPK crops, "other crop" class | Not started |
| Full-system vs RF-only evaluation, small usability test, report | Not started |

## Headline results (details in NOTES.md)
- Lab validation (PlantVillage): 97.6% accuracy, macro-F1 0.977.
- PlantDoc test (independent field images, never trained on): 27.0% (original) -> 44.1% (v1) -> 50.5% (v2, about 41-60%).
- FieldPlant held-out test: 19.6% -> 35.9% -> 91.3%, but only 3 classes and 64 of 92 images are healthy tomato. In-domain result, not evidence of generalization.

## Next steps
1. Commit the v2 results and back up models/mobilenetv3_large_100_field2_best.pt (model files are git-ignored).
2. Rebuild the Random Forest crop and fertilizer models in this repo (needs the original dataset names).
3. Build the advisory layer: guide library, retrieval, English and Urdu answers, "ask a local expert" fallback.
4. Build the Streamlit app around the top-3 design.
5. Add wheat (Pakistan Zenodo set, CC BY 4.0) and an "other crop" class, then retrain.
6. Evaluate the full system against RF-only, run a small usability test, write the report.

## Open decisions
- Which datasets the original Kissan AI Random Forest models used.
- Confidence thresholds for the "ask an expert" fallback: choose on field-validation data, never on a test set.
