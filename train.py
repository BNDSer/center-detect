from ultralytics import YOLO
import cv2
import time
import os
import sys


def train():
    model = YOLO("yolov8n.pt")
    # model.train(data="./zichen/dataset/test_armor_entire/data.yaml", epochs=200, imgsz = 512, workers = 0)
    # model.train(data="E:/ZichenFeng/RobotMaster/zichen/dataset/ai_label_test/data.yaml", epochs=20, imgsz = 512, workers = 0)
    model.train(data="./energy_buff/data.yaml", epochs=150, imgsz = 640, workers = 4, device=0)
    


if __name__ == "__main__":
    train()

