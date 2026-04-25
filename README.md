# Swin Transformer – Wildfire Semantic Segmentation

The objective of this project is to perform pixel-level semantic segmentation
of wildfire regions in aerial and thermal RGB images.
It employs a Swin Transformer (Swin-T) backbone to classify each pixel as
fire or non-fire, enabling precise localization of open flame areas.

---

## Dataset

Two public datasets were combined and carefully filtered to form the final training set.

**Fire Segmentation Dataset**

Link: https://www.kaggle.com/datasets/killa92/fire-segmentation-dataset
Key characteristics:
- RGB aerial images of fire scenes with corresponding binary masks.
- Many samples were discarded due to low mask quality (smoke without visible flame,
  incorrect annotations).
- Filtering: IoU-based quality check between the ground truth mask and red/orange
  pixel regions. Only samples with IoU above an adaptive threshold were kept.

**FLAME 3 Computer Vision Subset (Sycan Marsh)**

Link: https://www.kaggle.com/datasets/wildcatlab/flame-3-computer-vision-subset-sycan-marsh
Key characteristics:
- Paired RGB and thermal infrared images of prescribed burns.
- Thermal frames were used to generate fire masks (brightness thresholding + morphology).
- Filtering: only frames where visible flame covers at least 50% of the thermal mask
  area were retained, ensuring masks reflect actual open flame rather than smoke.

Both filtered subsets were merged into a single dataset of approximately 800
high-quality image–mask pairs.

---

## Repository Structure

- `wildfire-segmentation-swin.ipynb` – main Jupyter Notebook with dataset preparation,
  model definition, training and evaluation.
- `requirements.txt` – list of Python dependencies required to run the notebook.
- `results/` – example predictions with probability maps and bounding box overlays.

---

## Model Architecture – Swin Transformer Segmentation

The model uses a Swin Transformer Tiny backbone for hierarchical feature extraction,
followed by a segmentation head for pixel-wise binary classification.

Input:
- RGB image of shape 224×224×3, normalized with ImageNet statistics.

Backbone – Swin-T:
- Patch partition: splits the image into non-overlapping 4×4 patches.
- 4 stages of Swin Transformer blocks with shifted window self-attention (W-MSA / SW-MSA).
- Window size: 7×7 tokens. Patch merging between stages reduces spatial resolution
  while doubling channel depth.
- Output feature maps at multiple scales (C, 2C, 4C, 8C channels).

Segmentation head:
- Upsampling path restores spatial resolution to the original input size.
- Final Conv2D(1, kernel_size=1) + Sigmoid produces a per-pixel fire probability map.

Design choices:
- Shifted window attention captures both local texture (flames, smoke edges) and
  global context (scene structure) with linear computational complexity.
- Multi-scale features allow the model to detect fire regions of varying size.
- Binary Cross-Entropy loss is used, suitable for imbalanced fire/non-fire pixel ratios.

---

## Model Training

The model was trained with the following configuration:

- Optimizer: Adam
- Loss function: Binary Cross-Entropy (BCE)
- Metric: IoU (Intersection over Union)
- Epochs: 40
- Hardware: Kaggle GPU (2× NVIDIA T4)

Training results:

- Validation IoU: 0.62
- The model reliably segments open flame regions under challenging conditions
  including smoke occlusion, varying illumination and partial overlap.

---

## Post-processing – Fire Region Localization

After the model produces a probability map, the following post-processing pipeline
is applied to generate clean bounding box predictions:

1. Binarize the probability map using a confidence threshold (default: 0.28).
2. Apply morphological closing (ellipse kernel 7×7) to fill gaps within fire regions.
3. Apply morphological opening to remove small isolated noise patches.
4. Find external contours of the cleaned binary mask.
5. Filter contours by minimum area to suppress residual false positives.
6. Draw bounding boxes around retained contours and overlay them on the original image.

This pipeline reduces false positives and produces clear visual outputs with
detected fire regions highlighted on the original image.

---

## Requirements

The project uses the following Python packages (see requirements.txt):

- torch>=2.0
- torchvision>=0.15
- numpy>=1.24
- Pillow>=10.0
- opencv-python>=4.8
- matplotlib>=3.7
- scipy>=1.11
- tqdm>=4.65
- timm>=0.9

Install PyTorch separately following the official guide:
https://pytorch.org/get-started/locally/

---

## References

- Liu et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.
  ICCV 2021. https://arxiv.org/abs/2103.14030
