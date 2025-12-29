import cv2
import os
import numpy as np
from ultralytics import YOLO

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
    cv2.circle(result_img, final_center_crop, 3, (255, 0, 0), -1)
    cv2.circle(result_img, final_center_crop, 8, (255, 0, 0), 1)
    
    # 添加坐标文本
    text = f"Center: ({final_center_crop[0]}, {final_center_crop[1]})"
    cv2.putText(result_img, text, (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    
    return result_img

def main():
    # 加载YOLOv8模型
    model = YOLO('./runs/detect/train/weights/best.pt')
    
    # 设置图片目录路径
    image_dir = "./dataset/images"
    output_dir = "./result_video"
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取目录中所有图片文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(image_extensions)]
    image_files.sort()
    
    if not image_files:
        print(f"在目录 {image_dir} 中未找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片，开始推理...")
    
    # 读取第一张图片以获取帧尺寸
    first_image_path = os.path.join(image_dir, image_files[0])
    first_frame = cv2.imread(first_image_path)
    if first_frame is None:
        print(f"无法读取第一张图片: {image_files[0]}")
        return
    
    frame_height, frame_width = first_frame.shape[:2]
    
    # 设置视频保存参数
    output_video_path = "./yolov8_circle_detection_output.mp4"
    fps = 10
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
    
    if not out.isOpened():
        print(f"无法创建视频文件: {output_video_path}")
        return
    
    print(f"视频将保存到: {output_video_path}")
    
    # 创建显示窗口
    cv2.namedWindow('YOLOv8目标检测与圆心定位', cv2.WINDOW_NORMAL)
    frame_delay = int(1000 / fps)
    
    # 顺序读取并处理每张图片
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        
        # 读取图片
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"无法读取图片: {image_file}")
            continue
        
        # 运行YOLOv8推理
        results = model(frame, conf=0.5)
        
        # 在图片上绘制YOLOv8检测结果
        annotated_frame = results[0].plot()
        
        # 对每个检测到的目标进行圆心检测
        detections_count = 0
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            class_ids = r.boxes.cls.cpu().numpy()
            confidences = r.boxes.conf.cpu().numpy()
            
            for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
                x1, y1, x2, y2 = map(int, box)
                
                # 裁剪检测到的目标区域
                crop_img = frame[y1:y2, x1:x2]
                if crop_img.size == 0:
                    continue
                
                # 对裁剪区域进行圆心检测
                center, circles, circle_result = detect_target_center(crop_img, (x1, y1, x2, y2))
                
                if center is not None:
                    # 在原图上绘制圆心检测结果
                    cv2.circle(annotated_frame, center, 8, (255, 0, 0), -1)  # 蓝色实心圆点
                    cv2.circle(annotated_frame, center, 15, (255, 0, 0), 3)  # 蓝色外圈
                    
                    # 添加圆心坐标文本
                    text = f"Center: ({center[0]}, {center[1]})"
                    cv2.putText(annotated_frame, text, (center[0] + 20, center[1] - 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    
                    # 在裁剪结果图像上绘制圆
                    if circle_result is not None:
                        # 使用统一的绘制函数
                        circle_result_with_drawing = draw_circles_on_result(
                            circle_result, circles, center, (x1, y1, x2, y2)
                        )
                        
                        # 保存圆心检测结果图像
                        crop_save_path = os.path.join(output_dir, 
                                                    f"{os.path.splitext(image_file)[0]}_detection_{detections_count}.jpg")
                        cv2.imwrite(crop_save_path, circle_result_with_drawing)
                    
                    detections_count += 1
        
        # 显示文件名和进度信息
        current_index = image_files.index(image_file) + 1
        total_count = len(image_files)
        info_text = f"{image_file} ({current_index}/{total_count}) - 检测到{detections_count}个目标"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 显示处理后的图片
        cv2.imshow('YOLOv8目标检测与圆心定位', annotated_frame)
        
        # 将处理后的帧写入视频文件
        out.write(annotated_frame)
        print(f"已处理: {image_file} - 检测到{detections_count}个目标")
        
        # 控制播放速度
        key = cv2.waitKey(frame_delay) & 0xFF
        if key == ord('q'):
            print("用户中断播放")
            break
        elif key != 255:
            continue
    
    # 释放资源
    out.release()
    cv2.destroyAllWindows()
    print(f"处理完成！视频已保存到: {output_video_path}")
    print(f"圆心检测结果图像保存在: {output_dir}")

if __name__ == "__main__":
    main()