import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
from ultralytics import RTDETR
if __name__ == "__main__":
    model = YOLO("/DATA/wqs/ultralytics-main/best-m.pt")
    model.val(
    data="/DATA/wqs/yolov8/data/dvod.yaml",
    device='0,1',
    epochs=100,
    imgsz=640,
    batch=12,
    workers=8
    )