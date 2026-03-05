# Diabetic Retinoplathy EfficientNet pipeline

### [Diabetic Retinoplathy Dataset](https://www.kaggle.com/datasets/mhshanto007/balanced-diabetic-retinopathy-dataset-for-research?utm_source=chatgpt.com) was used for this pipeline.
### The Validation Set of images contain 4427 images. Initial training was EfficientNet_B0 (pre-trained) and then done on the EfficientNet_B3 (ImageNet pre-trained)

## Test results of EfficientNet_B0 (pre-trained)
- Accuracy: 66.77%
- Macro F1: 0.6726

### Key Insights
- Strong detection of Severe and Proliferative DR.
- Most confusion occurs between No_DR and Mild DR.

## Test results of EfficientNet_B0 (pre-trained)
- Accuracy: 72.74%
- Macro F1: 0.7336

### Key Insights
- Strong performance on Severe and Proliferative DR
- Mild DR classification remains the most challenging