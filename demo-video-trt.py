import cv2
import os
import numpy as np
import sys

# 更安全的路径设置方式
modified_yolo_path = '/media/zichen/E/pruning/ultralytics'
if os.path.exists(modified_yolo_path):
    sys.path.insert(0, modified_yolo_path)
    print(f"✅ 已添加修改路径: {modified_yolo_path}")
else:
    print(f"❌ 路径不存在: {modified_yolo_path}")
    sys.exit(1)

# 验证修改是否生效
try:
    from ultralytics.utils.callbacks.tensorboard import callbacks
    if "on_show_bn_weights_and_bias" in callbacks:
        print("✅ BN可视化回调已注册")
    else:
        print("❌ BN可视化回调未注册")
        print("可用回调:", list(callbacks.keys()))
except Exception as e:
    print(f"❌ 导入失败: {e}")

from ultralytics import YOLO

import torch

def detect_target_center_old(crop_img, crop_region):
    """
    检测靶标图案的圆心坐标
    
    参数:
        crop_img: 裁剪后的目标区域图像
        crop_region: 裁剪区域在原图中的坐标 (x1, y1, x2, y2)
    
    返回:
        final_center: 检测到的圆心在原图中的坐标 (x, y)
        circles: 检测到的所有圆的信息 (cx, cy, radius)
        result_img: 原始裁剪图像（不绘制任何内容）
    """
    if crop_img is None or crop_img.size == 0:
        return None, None, None
    
    img_original = crop_img.copy()
    if len(crop_img.shape) == 3:
        img_gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = crop_img
    
    height, width = img_gray.shape
    x1, y1, x2, y2 = crop_region
    
    # 图像预处理 - 增强对比度和减少噪声
    img_eq = cv2.equalizeHist(img_gray)
    img_blur = cv2.GaussianBlur(img_eq, (5, 5), 0)
    
    # 霍夫圆检测参数调优
    min_radius = int(min(height, width) * 0.2)
    max_radius = int(min(height, width) * 0.45)
    
    circles = cv2.HoughCircles(
        img_blur, 
        cv2.HOUGH_GRADIENT, 
        dp=1,
        minDist=int(min(height, width) * 0.3),
        param1=50,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    # 圆心检测结果处理
    detected_centers = []
    detected_radii = []
    detected_circles = None
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        detected_circles = circles[0]  # 保存所有检测到的圆
        
        for i in circles[0, :]:
            center = (i[0], i[1])
            radius = i[2]
            detected_centers.append(center)
            detected_radii.append(radius)
    
    # 确定最终圆心
    final_center = None
    final_radius = 0
    
    if detected_centers:
        max_radius_idx = np.argmax(detected_radii)
        roi_center = detected_centers[max_radius_idx]
        final_radius = detected_radii[max_radius_idx]
        # 转换到原图坐标
        final_center = (x1 + roi_center[0], y1 + roi_center[1])
    else:
        # 使用裁剪区域中心作为默认值
        roi_center = (width // 2, height // 2)
        final_center = (x1 + roi_center[0], y1 + roi_center[1])
    
    # 返回原始图像，不绘制任何内容
    result_img = img_original.copy()
    return final_center, detected_circles, result_img

def detect_target_center(crop_img, crop_region):
    """
    检测靶标图案的圆心坐标 - 添加5像素蒙版版本
    
    参数:
        crop_img: 裁剪后的目标区域图像
        crop_region: 裁剪区域在原图中的坐标 (x1, y1, x2, y2)
    
    返回:
        final_center: 检测到的圆心在原图中的坐标 (x, y)
        circles: 检测到的所有圆的信息 (cx, cy, radius)
        result_img: 原始裁剪图像（不绘制任何内容）
    """
    if crop_img is None or crop_img.size == 0:
        return None, None, None
    
    img_original = crop_img.copy()
    if len(crop_img.shape) == 3:
        img_gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = crop_img
    
    height, width = img_gray.shape
    x1, y1, x2, y2 = crop_region
    
    # 2. 亮度过滤预处理
    low_threshold = 30
    high_threshold = 180
    
    # 创建亮度掩码
    _, high_mask = cv2.threshold(img_gray, high_threshold, 255, cv2.THRESH_BINARY)
    _, low_mask = cv2.threshold(img_gray, low_threshold, 255, cv2.THRESH_BINARY)
    target_region_mask = cv2.bitwise_and(low_mask, cv2.bitwise_not(high_mask))
    
    # 应用亮度过滤
    img_filtered = cv2.bitwise_and(img_gray, img_gray, mask=target_region_mask)
    
    # 3. 添加5像素宽蒙版以滤除周边低亮轮廓
    kernel_5px = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # 对高亮区域进行膨胀，扩大5像素
    expanded_high_mask = cv2.dilate(high_mask, kernel_5px, iterations=1)
    
    # 创建新的掩码：排除膨胀后的高亮区域及其周围5像素
    exclude_high_mask = cv2.bitwise_not(expanded_high_mask)
    
    # 结合原有的亮度过滤掩码
    combined_mask = cv2.bitwise_and(target_region_mask, exclude_high_mask)
    
    # 应用新的组合掩码
    img_enhanced_filtered = cv2.bitwise_and(img_gray, img_gray, mask=combined_mask)
    
    # 4. 修复对比度增强的形状不匹配问题
    img_enhanced = np.zeros_like(img_gray)
    
    # 获取非零像素的位置
    non_zero_indices = np.where(combined_mask > 0)
    
    if len(non_zero_indices[0]) > 0:
        # 提取非零像素值
        non_zero_values = img_enhanced_filtered[non_zero_indices]
        
        # 确保是一维数组
        if non_zero_values.ndim > 1:
            non_zero_values = non_zero_values.flatten()
        
        # 对非零像素进行直方图均衡化
        if non_zero_values.size > 0:
            enhanced_values = cv2.equalizeHist(non_zero_values.astype(np.uint8))
            
            # 确保形状匹配
            if enhanced_values.shape == non_zero_values.shape:
                img_enhanced[non_zero_indices] = enhanced_values
            else:
                # 如果形状不匹配，使用备用方法
                img_enhanced = cv2.equalizeHist(img_enhanced_filtered)
        else:
            img_enhanced = img_enhanced_filtered
    else:
        img_enhanced = img_enhanced_filtered
    
    # 5. 形态学处理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    img_morph = cv2.morphologyEx(img_enhanced, cv2.MORPH_CLOSE, kernel)
    img_morph = cv2.morphologyEx(img_morph, cv2.MORPH_OPEN, kernel)
    
    # 6. 霍夫圆检测
    min_radius = int(min(height, width) * 0.2)
    max_radius = int(min(height, width) * 0.4)
    
    img_blur = cv2.GaussianBlur(img_morph, (5, 5), 0)
    
    circles = cv2.HoughCircles(
        img_blur, 
        cv2.HOUGH_GRADIENT, 
        dp=1.2,
        minDist=int(min(height, width) * 0.7),
        param1=30,
        param2=20,
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    # 7. 检测结果处理
    final_center = None
    detected_circles = None
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        detected_circles = circles[0]  # 保存所有检测到的圆
        
        # 选择最接近图像中心的圆
        image_center = (width // 2, height // 2)
        distances = []
        for i in circles[0, :]:
            center = (i[0], i[1])
            distance = np.sqrt((center[0]-image_center[0])**2 + (center[1]-image_center[1])**2)
            distances.append(distance)
        
        closest_idx = np.argmin(distances)
        final_center = (circles[0, closest_idx, 0], circles[0, closest_idx, 1])
    else:
        # 备用方法：使用轮廓分析
        # 二值化
        _, binary = cv2.threshold(img_morph, 10, 255, cv2.THRESH_BINARY)
        
        # 查找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # 选择面积最大的轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            
            # 计算轮廓的矩
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                final_center = (cx, cy)
            else:
                final_center = (width // 2, height // 2)
        else:
            final_center = (width // 2, height // 2)
    
    # 转换到原图坐标
    final_center = (x1 + final_center[0], y1 + final_center[1])
    
    # 返回原始图像，不绘制任何内容
    result_img = img_original.copy()
    return final_center, detected_circles, result_img

def draw_circles_on_result(result_img, circles, final_center, crop_region=None):
    """
    在结果图像上绘制检测到的圆和最终圆心
    
    参数:
        result_img: 要绘制的图像
        circles: 检测到的圆的信息
        final_center: 最终圆心坐标
        crop_region: 裁剪区域坐标（如果提供，则final_center需要转换到裁剪区域坐标）
    
    返回:
        result_img: 绘制了圆的图像
    """
    # 如果图像是灰度图，转换为BGR以便绘制彩色圆
    if len(result_img.shape) == 2:
        result_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2BGR)
    
    # 转换final_center到裁剪区域坐标（如果需要）
    if crop_region is not None:
        x1, y1, x2, y2 = crop_region
        final_center_crop = (final_center[0] - x1, final_center[1] - y1)
    else:
        final_center_crop = final_center
    
    # 绘制检测到的圆
    if circles is not None:
        for circle in circles:
            cx, cy, radius = circle[0], circle[1], circle[2]
            cv2.circle(result_img, (cx, cy), radius, (0, 255, 0), 1)
            cv2.circle(result_img, (cx, cy), 2, (0, 0, 255), -1)
    
    # 绘制最终圆心
    cv2.circle(result_img, final_center_crop, 3, (0, 255, 0), -1)
    cv2.circle(result_img, final_center_crop, 4, (0, 255, 0), 1)
    
    # 添加坐标文本
    text = f"Center: ({final_center_crop[0]}, {final_center_crop[1]})"
    cv2.putText(result_img, text, (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    
    return result_img

def main():
    # 加载YOLOv8模型
    # model = YOLO('/media/zichen/E/pruning/runs/energy_buff/weights/best.pt')
    model = YOLO('/media/zichen/E/pruning/runs/buff_pruning_11_5/energy_buff_prune_finetune6/weights/best_fp16_dynamic.engine',
                 task ='detect'
                 )
    
    # model.model.names = ['active']
    # model.overrides['names'] = ['active']
    '''if hasattr(model, "model") and hasattr(model.model, "names"):
        model.model.names = ['active']
    else:
        setattr(model, "names_", ['active'])
'''

    print("当前设备:", "CUDA" if torch.cuda.is_available() else "CPU")
    print("模型设备:", model.device)
    
    # 读取本地视频
    video_path = "/media/zichen/F/datasets/2024国赛/步兵/2024_8_3_场地道具能量机关/麦轮2.mp4"  # ← 你的视频路径
    cap = cv2.VideoCapture(video_path)
    
    # 读取原视频帧率 
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    frame_delay = int(1000 / fps_video) if fps_video > 0 else 33  # 每帧延时(毫秒)

    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return
    
    # 创建显示窗口
    cv2.namedWindow('video inference', cv2.WINDOW_NORMAL)
    
    print("开始视频推理，按 Q 键退出。")
    import time

    # 新增：统计推理时间和帧数
    total_infer_time = 0.0
    total_frames = 0

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            print("视频播放结束或无法读取帧。")
            break

        # 运行YOLOv8推理
        # results = model(frame, conf=0.5)

        # 将帧resize为640x640以匹配模型输入大小
        frame = cv2.resize(frame, (640, 640))
        # trt推理
        results = model.predict(
                        source=frame,  # 输入视频路径
                        device=0,
                        imgsz=640,
                        conf=0.5,
                        show=True,
                        )
        
        # annotated_frame = results[0].plot()
        annotated_frame = results[0]
        
        # 修改预测结果标签
        for r in results:
            r.names = ['active']
            # 如果要打印/显示类别名：
            for box in r.boxes:
                print('Detected:', r.names[int(box.cls)])

        # 对每个检测到的目标进行圆心检测
        detections_count = 0
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            class_ids = r.boxes.cls.cpu().numpy()
            confidences = r.boxes.conf.cpu().numpy()

            for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
                x1, y1, x2, y2 = map(int, box)
                crop_img = frame[y1:y2, x1:x2]
                if crop_img.size == 0:
                    continue

                center, circles, circle_result = detect_target_center(crop_img, (x1, y1, x2, y2))

                if center is not None:
                    cv2.circle(annotated_frame, center, 8, (0, 255, 0), -1)
                    cv2.circle(annotated_frame, center, 30, (0, 255, 0), 3)
                    text = f"Center: ({center[0]}, {center[1]})"
                    cv2.putText(annotated_frame, text, (center[0] + 20, center[1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    detections_count += 1

        # 计算实时帧率和推理时间
        end_time = time.time()
        infer_time_ms = (end_time - start_time) * 1000
        fps = 1 / (end_time - start_time + 1e-8)

        # 累加统计
        total_infer_time += infer_time_ms
        total_frames += 1

        # 显示帧率与检测信息
        info_text = f"FPS: {fps:.2f} | {detections_count} targets detected"
        cv2.putText(annotated_frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # 显示视频帧
        cv2.imshow('video inference', annotated_frame)

        key = cv2.waitKey(frame_delay) & 0xFF

        if key == ord('q'):
            print("用户中断播放。")
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("视频处理完成。")

    # 新增：输出平均推理时间和平均帧率
    if total_frames > 0:
        avg_infer_time = total_infer_time / total_frames
        avg_fps = 1000.0 / avg_infer_time
        print(f"平均推理时间: {avg_infer_time:.2f} ms")
        print(f"平均帧率: {avg_fps:.2f} FPS")
    else:
        print("无有效帧，无法统计平均推理时间和帧率。")


if __name__ == "__main__":
    main()