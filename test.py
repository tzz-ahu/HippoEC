import warnings

warnings.filterwarnings("ignore")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("/DATA/was/ultralytics-main/best-m.pt")
    model.val(data="/DATA/was/yolov8/data/dvod.yaml", device="0,1", epochs=100, imgsz=640, batch=12, workers=8)
