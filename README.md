# YOLO11 Safety Helmet Detection and Deployment

基于 YOLO11m 的工业安全目标检测训练与部署项目，面向人员与安全帽检测场景，覆盖 Pascal VOC 数据集转换、模型训练、指标评估、批量推理、ONNX 导出、ONNXRuntime CUDA 推理和 FastAPI 在线服务。

![sample detection](assets/sample_detection.jpg)

## Highlights

- 数据集：VOC2028 安全帽数据集，包含 `person` 和 `hat` 两类目标。
- 训练模型：YOLO11m，`imgsz=800`，`epochs=100`，`batch=32`。
- 测试集：1517 张图像，24436 个目标实例。
- 部署链路：`best.pt -> best.onnx -> ONNXRuntime CUDA -> FastAPI`。
- 输出形式：检测 JSON、可视化图片、批量推理结果、在线接口。

## Metrics

测试集指标：

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.932 | 0.924 | 0.958 | 0.633 |
| person | 0.942 | 0.934 | 0.966 | 0.524 |
| hat | 0.922 | 0.915 | 0.950 | 0.742 |

ONNXRuntime CUDA 推理：

| Backend | Images | Avg Latency | Detections |
| --- | ---: | ---: | ---: |
| CUDAExecutionProvider | 1517 | 15.568 ms/image | 24763 |

训练曲线与混淆矩阵：

![training curves](assets/training_curves.png)

![confusion matrix](assets/confusion_matrix_normalized.png)

## Project Structure

```text
yolo11-detection-deploy/
  apps/
    api.py                         # FastAPI online inference service
  configs/
    dataset.yaml                   # YOLO dataset config
    project.yaml                   # Project-level config
  scripts/
    00_check_env.py                # Environment check
    01_prepare_dirs.py             # Create dataset folders
    02_train_yolo.py               # YOLO11 training launcher
    03_predict.py                  # Ultralytics prediction launcher
    04_export_onnx.py              # Export PT to ONNX
    05_convert_voc_to_yolo.py      # Pascal VOC to YOLO converter
    06_test_detect.py              # Batch detection with PT/ONNX through Ultralytics
    07_onnxruntime_infer.py        # Pure ONNXRuntime inference
  src/
    detector.py                    # Ultralytics detector wrapper
    onnxruntime_detector.py        # ONNXRuntime detector wrapper
  assets/                          # README visual assets
  reports/                         # Metrics and dataset summaries
  weights/                         # Local final weights, ignored by git
  VOC2028/                         # Local raw dataset, ignored by git
  data/                            # Local YOLO dataset, ignored by git
  runs/                            # Local training/inference outputs, ignored by git
```

## Environment

Anaconda Prompt:

```bat
cd /d D:\asfnhbaiodsuhf\yolo11-detection-deploy
conda activate object_detection
pip install -r requirements.txt
```

Check environment:

```bat
python scripts\00_check_env.py
```

If ONNXRuntime CUDA reports `cudnn64_9.dll` missing, reinstall the GPU runtime dependencies:

```bat
pip uninstall -y onnxruntime onnxruntime-gpu
pip install -U "onnxruntime-gpu[cuda,cudnn]"
```

Verify ONNXRuntime GPU:

```bat
python -c "import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"
```

Expected provider:

```text
CUDAExecutionProvider
```

## Dataset

Raw VOC layout:

```text
VOC2028/
  Annotations/
  ImageSets/Main/
  JPEGImages/
```

Convert Pascal VOC to YOLO format:

```bat
python scripts\05_convert_voc_to_yolo.py --voc-root VOC2028 --output data
```

Generated YOLO layout:

```text
data/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Dataset config:

```yaml
path: D:/asfnhbaiodsuhf/yolo11-detection-deploy/data
train: images/train
val: images/val
test: images/test

names:
  0: person
  1: hat
```

If the project is moved to a cloud server, update `path` to the server-side absolute path, for example:

```yaml
path: /root/yolo11-detection-deploy/data
```

## Train

Quick smoke training:

```bat
python scripts\02_train_yolo.py --data configs\dataset.yaml --model yolo11n.pt --epochs 3 --imgsz 640 --batch 16 --device 0 --workers 0
```

Final training command:

```bat
python scripts\02_train_yolo.py --data configs\dataset.yaml --model yolo11m.pt --epochs 100 --imgsz 800 --batch 32 --device 0 --workers 4
```

Training output:

```text
runs/detect/train/
```

The final packaged weights are stored locally as:

```text
weights/best.pt
weights/best.onnx
```

## Evaluate

Validation set:

```bat
python -c "from ultralytics import YOLO; model=YOLO(r'weights\best.pt'); model.val(data=r'configs\dataset.yaml', split='val', imgsz=800, batch=16, device=0, workers=0)"
```

Test set:

```bat
python -c "from ultralytics import YOLO; model=YOLO(r'weights\best.pt'); model.val(data=r'configs\dataset.yaml', split='test', imgsz=800, batch=16, device=0, workers=0)"
```

## Predict

Batch detection with Ultralytics:

```bat
python scripts\06_test_detect.py --source data\images\test --output runs\test_detect --device 0 --imgsz 800 --conf 0.35
```

Single image:

```bat
python scripts\06_test_detect.py --source data\images\test\000002.jpg --output runs\test_one --device 0
```

Output:

```text
runs/test_detect/
  visualized images
  detections.json
  summary.json
```

## Export ONNX

```bat
python scripts\04_export_onnx.py --weights weights\best.pt --imgsz 800 --device 0
```

If the exported ONNX is saved under `runs/detect/train/weights/`, copy it to:

```text
weights/best.onnx
```

## ONNXRuntime Inference

Pure ONNXRuntime CUDA inference:

```bat
python scripts\07_onnxruntime_infer.py --source data\images\test --output runs\onnxruntime_testset_cuda --provider cuda --imgsz 800 --conf 0.35
```

CPU fallback:

```bat
python scripts\07_onnxruntime_infer.py --source data\images\test\000002.jpg --output runs\onnxruntime_cpu --provider cpu --imgsz 800 --conf 0.35
```

## FastAPI Service

Start service:

```bat
set DETECTOR_BACKEND=onnxruntime
set YOLO_WEIGHTS=weights\best.onnx
set ORT_PROVIDER=cuda
set YOLO_IMGSZ=800
set YOLO_CONF=0.35
python -m uvicorn apps.api:app --host 127.0.0.1 --port 8000
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Endpoints:

```text
GET  /health
POST /predict
POST /predict/visualize
```

Command-line JSON test:

```bat
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@data\images\test\000002.jpg"
```

Command-line visualization test:

```bat
curl -X POST "http://127.0.0.1:8000/predict/visualize" -F "file=@data\images\test\000002.jpg" --output runs\api_visualize.jpg
```

Stop service:

```text
Ctrl + C
```

## GitHub Notes

The following local artifacts are ignored by git:

```text
VOC2028/
data/
runs/
weights/
*.pt
*.onnx
```

Before running the deployed project after cloning, prepare at least one of these:

```text
weights/best.pt
weights/best.onnx
```

Large weights can be uploaded through GitHub Releases, cloud storage, or regenerated by training and ONNX export.

## Resume Line

基于 YOLO11m 构建工业安全场景人员与安全帽检测系统，完成 Pascal VOC 数据解析、YOLO 格式转换、模型训练与测试评估，在 1517 张测试图像上达到 mAP50 95.8%、mAP50-95 63.3%；将模型导出为 ONNX，并基于 ONNXRuntime CUDAExecutionProvider 实现 GPU 推理部署，平均推理耗时约 15.6 ms/image，同时封装 FastAPI 在线推理接口，支持检测 JSON 与可视化结果输出。
