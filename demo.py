import warnings

warnings.filterwarnings("ignore")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("/DATA/was/ultralytics-main/best-m.pt")
    # model = YOLO("/DATA/was/ultralytics-main/runs/detect/train/weights/best.pt")

    model.predict(
        source="/DATA/was/yolov8/datasets/VT-VOD/DVOD2025/VOD2025/images/31mv1/RGB/",
        device="0",
        imgsz=640,
        conf=0.25,
        iou=0.45,
        batch=16,
        save=True,
        save_txt=True,
        save_conf=True,
        project="/DATA/was/ultralytics-main/runs/detect",
        name="predict",
        exist_ok=True,
        stream=False,
        verbose=True,
    )
