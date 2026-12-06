# Brain Tumor Detection with YOLO11
Detects brain tumors in MRI slices using YOLO11n and YOLO11s,
fine-tuned on the Ultralytics Brain Tumor dataset.

## What it does
- Trains and compares YOLO11n vs YOLO11s
- Evaluates precision, recall, mAP50, mAP50-95
- Error analysis (false alarms, misses, misclassifications)
- ONNX export and CPU/GPU speed benchmark
- Gradio demo

## Run
Open the notebook in Google Colab, set Runtime to T4 GPU, Run all.

## Results
(Add your table here.)

Research demo only, not a clinical tool.

## Results

Evaluated on the validation split (121 images, 123 tumor instances).

| Model | Params (M) | Precision | Recall | mAP50 | mAP50-95 | GPU ms/img |
|-------|-----------:|----------:|-------:|------:|---------:|-----------:|
| YOLO11n | 2.60 | 0.958 | 0.936 | 0.980 | 0.732 | 5.52 |
| YOLO11s | 9.43 | 0.923 | 0.976 | 0.980 | 0.747 | 10.38 |

**Error analysis (YOLO11s, IoU ≥ 0.5, conf ≥ 0.25):**
115 correct detections, 6 false alarms, 8 missed tumors, 0 misclassifications.
11 of 121 validation images had at least one error.

**Inference speed (YOLO11n, ms per image, including pre/post-processing):**

| Setup | ms/img |
|-------|-------:|
| PyTorch GPU | 12.8 |
| PyTorch CPU | 131.7 |
| ONNX CPU | 103.3 |

## Figures

![Training curves](training_curves.png)
![Normalized confusion matrix](confusion_matrix.png)
![Failure cases (green = ground truth, red = prediction)](failure_cases(1).png)
