# xai-brain-tumor-mri-assignment2
# Explainable AI on Brain Tumour MRI (LRP and Grad-CAM)

WQF7009 Explainable AI, Assignment 2, Semester 1, 2026-2027
Rutuja Omprakash Popate (26071137)

## What this project does
A VGG16 classifier is trained to classify brain MRI slices into four classes:
glioma, meningioma, pituitary tumour and no tumour. Its predictions are then
explained with two XAI methods on the same images:
- **LRP** (Layer-wise Relevance Propagation)
- **Grad-CAM**

The code is adapted from `05_lrp.py` in https://github.com/deepfindr/xai-series.

## Dataset (not included in this repository)
Brain Tumor Classification (MRI) dataset by Sartaj Bhuvaji:
https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet

Place it as:
```
data/brain_mri/training/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/
data/brain_mri/testing/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/
```

## Files
- `05_lrp.py`: training, evaluation, LRP, Grad-CAM, explanation metrics and checks
- `utils.py`: helper file from the starter repository
- `outputs/`: results produced by the script
  - `classification_report.txt`, `confusion_matrix.png`, `clinical_errors.txt`
  - `explain_*.png`: MRI, LRP and Grad-CAM figures for the selected cases
  - `explanation_metrics.csv`: region and overlap measures for the explanations
  - `sanity_checks.txt`: LRP conservation check, duplicate check and file names
  - `leak_free_evaluation.txt`: results on test images with no training copy

## How to run
1. Put the dataset in `data/brain_mri/` as shown above.
2. Install the packages:
   `pip install torch torchvision numpy matplotlib pillow pandas scikit-learn`
3. Run from this folder: `python 05_lrp.py`

The first run extracts features and trains the classifier layers on CPU (about
10 to 15 minutes) and saves `brain_vgg16.pth` (not included because of its size).
Later runs reuse it.

## Main results
- Accuracy on all 394 test images: 80.5%.
- 251 of the 394 test images have an identical copy in the training set. On the
  143 test images without a training copy, accuracy is 48.3% and glioma recall is
  0.12 (10 of 82).
- Both explanation methods often highlighted skull edges, image borders or
  background instead of the lesion. No lesion annotations or clinician review
  were available, so the heatmaps are not validated.

## Limitations
This is a coursework project. It is not a medical device and must not be used
for diagnosis. The model was not retrained on a de-duplicated training set.
