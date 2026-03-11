**Training instructions**
- **Project Root:**: `c:\Users\EUC User\Downloads\detect11`
- **Dataset:** Ensure `data.yaml` exists in the project root and points to your `train/`, `val/`, and `names` entries using relative or absolute paths. Labels should be in YOLO format (one txt per image: class x_center y_center width height, normalized).

Steps to run (PowerShell):
```powershell
# create and activate a venv (optional but recommended)
python -m venv .venv; .\.venv\Scripts\Activate.ps1

# install dependencies
pip install -r requirements.txt

# start training (example)
python train.py --model yolov8n.pt --epochs 50 --batch 16 --imgsz 640 --name car_lp_exp
```

Notes and tips
- Choose a small model for quick experiments (`yolov8n.pt`, `yolov8s.pt`) and a larger one for final training.
- If you have multiple GPUs, pass `--device 0,1` or the CUDA devices you want.
- Results will be saved under `runs/train/<name>` (weights, logs, plots). The last/ best weights will be inside that folder.
- To evaluate after training with Ultralytics CLI: `yolo val model=runs/train/<name>/weights/best.pt data=data.yaml imgsz=640`

Example YOLOv11 Python usage
```python
from ultralytics import YOLO

# Load a YOLOv11 model (small variant)
model = YOLO("yolo11n.pt")

# Train the model using your `data.yaml`
train_results = model.train(
	data="data.yaml",
	epochs=100,
	imgsz=640,
	device="cpu",  # or set to GPU like "0"
)

# Validate on the validation set
metrics = model.val()

# Run inference on an image
results = model("path/to/image.jpg")
results[0].show()
```

If you want, I can:
- Run a quick check of `data.yaml` and your `train/ val/` paths.
- Start a small test training for 1-2 epochs to confirm setup.
