# Data sources and licences
- PlantVillage (lab images, base training): Hugging Face dataset mohanty/PlantVillage. Check the dataset card for licence terms before redistributing anything.
- PlantDoc (real-world images, CC BY 4.0): Singh et al., CoDS-COMAD 2020. https://github.com/pratikkayal/PlantDoc-Dataset
  - Train split: used for fine-tuning in v1 and v2 (near-duplicates of test images removed).
  - Test split: never trained on. Used as the independent field test.
- FieldPlant (field images from Cameroon, CC BY 4.0): Moupojou et al., IEEE Access 2023, doi 10.1109/ACCESS.2023.3263042. https://universe.roboflow.com/plant-disease-detection/fieldplant
  - Used from v2: leaf boxes cropped, split by original photo into train, val and test. The test part is never trained on.
  - Cassava crops are used only as an "unknown crop" test set.
- Pretrained weights: timm mobilenetv3_large_100.ra_in1k (ImageNet).
- Image files are not stored in this repo. Cite the original authors in the report; CC BY requires attribution.
