# AMSHiNet

[AMSHiNet.ipynb](AMSHiNet.ipynb) runs a trained YOLOv8 detector on high-resolution images. It uses the sizes of objects detected in the full image to choose a grid, then uses the number of detections in each grid cell to decide where to run finer slices. The notebook includes a VisDrone example and two ways to evaluate the merged detections against COCO ground truth.

For a visual overview, see [Supplementary Material A](Supplementary_Material_A.pdf). To run the notebook, start with [Setup](#setup). If you already have predictions, go to [Evaluation](#evaluation).

## Pipeline

The notebook calculates three thresholds once per run. It counts annotations per training image and takes the 25th, 50th, and 75th percentiles (`p25`, `p50`, and `p75`). Only images with at least one annotation contribute to these counts.

1. **Full image.** Run YOLOv8 once and keep the detections. The most frequent bounding-box size determines the grid for the next pass.
2. **Coarse crops.** Expand each grid cell by 60 pixels on each side, clipping at image boundaries. Run the detector on every padded crop. The detection count in that crop determines whether to slice it again.
3. **Fine slices.** Run SAHI on selected crops using square slices and the same overlap on both axes. The example uses 256 × 256 pixels. Within each crop, SAHI uses non-maximum suppression (NMS) at an intersection over union (IoU) threshold of 0.30.
4. **Merge.** Map crop detections back to the original image, filter boxes near cell boundaries, and clip them to the image. Combine them with the full-image detections and apply class-wise NMS at IoU 0.50.

### Grid selection

| Most frequent box size | Area in pixels² | Grid |
| --- | ---: | --- |
| Small | Below 1,024 | 4 × 4 |
| Medium | 1,024 to below 9,216 | 3 × 3 |
| Large | 9,216 or more | 2 × 2 |

Ties favor smaller objects. If the full-image pass finds no objects, the notebook still runs a 2 × 2 grid.

### Fine slicing by crop density

| Detections in the padded crop (`n`) | Fine-slice overlap |
| --- | --- |
| `n < p25` | Skip fine slicing and keep the coarse pass |
| `p25 <= n < p50` | 15% |
| `p50 <= n < p75` | 20% |
| `n >= p75` | 25% |

Padding gives the detector context beyond each cell. To limit duplicates, a coarse box must have at least 50% of its area inside the **unpadded** cell. A fine box qualifies if its center is inside the cell or at least 25% of its area overlaps the cell.

## Setup

Use the directory containing `AMSHiNet.ipynb` as the working directory. The saved notebook records Python 3.10.18, PyTorch 2.6.0+cu124, and CUDA 12.4. Install a matching PyTorch and torchvision pair for your hardware. In the same Python environment, install the remaining dependencies and launch Jupyter.

```sh
python -m pip install jupyterlab ultralytics numpy pillow opencv-python tqdm ensemble-boxes pycocotools
python -m jupyter lab AMSHiNet.ipynb
```

**SAHI compatibility matters.** Use the project's compatible SAHI build in the notebook kernel. This folder includes neither that build nor a version pin. The import cell references `get_prediction_batched`, `get_sliced_prediction_batched`, and `sahi.postprocess.ensemble_boxes_wbf`. The inference function also passes `postprocess_min_area=16` to `get_sliced_prediction`. The [upstream SAHI function](https://github.com/obss/sahi/blob/main/sahi/predict.py) lacks that keyword. Installing standard SAHI alone can therefore lead to an import error or a failure on the first fine slice.

<details>
<summary>Optional fallback for trying the workflow with SAHI 0.11.20</summary>

If you do not have the original build, install `python -m pip install sahi==0.11.20` in a separate environment with the dependencies above. In a **copy** of the notebook, make these changes.

1. Replace the `from sahi.predict import ...` line with `from sahi.predict import get_prediction, get_sliced_prediction`.
2. Remove both imports of `weighted_boxes_fusion`. The pipeline uses NMS.
3. Remove `postprocess_min_area=16,` from the fine-slice call. This drops the requested minimum-area setting and may change detections. Use the original build for comparisons with the reported experiments.

</details>

### Inputs

Supply the trained checkpoint, validation images, and COCO annotation files separately. The notebook uses these relative paths by default.

| Input | Path | Purpose |
| --- | --- | --- |
| YOLOv8 checkpoint | `models/yolov8/last.pt` | Weights shared by all three passes |
| Validation images | `../VisDrone/images` | Input images, all in one folder |
| Training annotations | `../VisDrone/annotations/visdrone_coco_train.json` | Density percentiles |
| Validation annotations | `../VisDrone/annotations/visdrone_coco_val.json` | Image IDs for export and ground truth for evaluation |

The image scan accepts `.jpg`, `.jpeg`, `.png`, and `.tif` without searching subfolders. Each filename stem must match a unique `images[].file_name` stem in the validation JSON. For example, `images/frame_001.jpg` maps to `frame_001`. Check that the detector's class IDs match the COCO category IDs. The exporter copies them directly.

## Run inference

1. Run **Import and Installation**. Set `pretrained_yolo8_model_path` to your checkpoint. The model uses confidence threshold `0.25` and device `"cuda:0"`. Choose `"cpu"` if CUDA is unavailable.
2. Run all cells under **AMSHiNet - Code Implementation** to define the helpers and inference function.
3. In **Inference**, set the input paths and run the following cell. Stop before **Evaluation** so you can select the output from this run.

```python
source_folder = "../VisDrone/images"
train_json_path = "../VisDrone/annotations/visdrone_coco_train.json"
gt_json_path = "../VisDrone/annotations/visdrone_coco_val.json"
slice_size = 256

predict_multilevel_fine_sliced_images_nms_improved(
    input_folder=source_folder,
    train_dataset_json_path=train_json_path,
    gt_dataset_json_path=gt_json_path,
    detection_model=detection_model,
    sliced_detection_model=detection_model,
    base_slice_size=slice_size,
)
```

The example overrides the function's default slice size of 512 pixels. The final NMS call fixes IoU at 0.50, so changing the function's `iou_threshold` argument alone has no effect. The function does not use `skip_box_threshold`.

For visualizations only, set `gt_json_path = None`. This also bypasses training-percentile calculation and sets all thresholds to zero. Every crop then qualifies for 25% overlap, and the notebook skips COCO export.

### Find the output

Read the directory printed after `Prediction results are successfully exported to`. The function writes files directly and returns `None`. Each run gets a new directory under `adaptive_grid_predictions/`, starting with `exp_NMS_adaptive_grid_improved_visdrone/`.

| File | Contents |
| --- | --- |
| `<image_stem>.png` | Final boxes with class labels and confidence scores |
| `run_log.txt` | Percentiles, grid choices, crop counts, inference times by level, and prediction totals before and after NMS |
| `result.json` | COCO detections with image ID, category ID, score, and `[x, y, width, height]` boxes in original image coordinates |

The notebook writes `result.json` only when a validation JSON was supplied and at least one prediction was exported. If it is missing, check the image count, detection totals, and conversion warnings in `run_log.txt`.

## Evaluation

**Use the actual run directory.** Both evaluation cells in the notebook point to `./result.json`. Replace that path with the file inside the selected run. The examples below use the first run's directory and save metrics alongside it in `results/eval.json`. For later runs, update the directory name. Use either method.

### Python in Jupyter

```python
from pathlib import Path
from sahi.scripts.coco_evaluation import evaluate

run_dir = Path("adaptive_grid_predictions/exp_NMS_adaptive_grid_improved_visdrone")
analysis = evaluate(
    dataset_json_path="../VisDrone/annotations/visdrone_coco_val.json",
    result_json_path=str(run_dir / "result.json"),
    out_dir=str(run_dir / "results"),
    return_dict=True,
)
print(analysis["export_path"])
```

### Command line

Run this from the notebook directory in the same environment. In a Jupyter cell, prefix the command with `!`.

```sh
sahi coco evaluate --dataset_json_path "../VisDrone/annotations/visdrone_coco_val.json" --result_json_path "adaptive_grid_predictions/exp_NMS_adaptive_grid_improved_visdrone/result.json" --out_dir "adaptive_grid_predictions/exp_NMS_adaptive_grid_improved_visdrone/results"
```

### Read the metrics

The [SAHI COCO evaluator](https://github.com/obss/sahi/blob/main/sahi/scripts/coco_evaluation.py) reports bounding-box average precision (AP) and average recall (AR). Overall AP averages IoU thresholds from 0.50 through 0.95. AP50 and AP75 use individual thresholds. Compare the small-object AP and AR rows to assess performance on small targets.

Use ground truth for the same image set you processed. For a subset run, use a matching subset of the validation annotations. If the scores look unexpectedly low, check the exported `image_id` and `category_id` values against the validation JSON first.
