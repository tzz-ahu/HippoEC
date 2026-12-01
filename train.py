import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
from ultralytics import RTDETR
if __name__ == "__main__":
    model = YOLO("/DATA/wqs/ultralytics-main/ultralytics/cfg/models/26/yolo26n.yaml")
   
    model.train(
    data="/DATA/wqs/yolov8-unaligned/data/flir.yaml",
    device='0,1',
    epochs=100,
    imgsz=640,
    batch=16,
    workers=8
    )