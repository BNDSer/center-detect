import cv2
import os
import numpy as np

output_dir = "./result"
os.makedirs(output_dir, exist_ok=True)

def detect_target_center(image_path):
    """
    检测靶标图案的圆心坐标 - 添加5像素蒙版版本
    """
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print("错误：无法读取图像，请检查文件路径")
        return None, None
    
    img_original = img.copy()
    
    # 检查图像类型
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()
        
    height, width = img_gray.shape
    
    print(f"图像尺寸: {width}x{height}")
    print(f"灰度值范围: {img_gray.min()} - {img_gray.max()}")
    
    # 2. 亮度过滤预处理
    low_threshold = 30
    high_threshold = 180
    
    print(f"亮度过滤范围: 保留 {low_threshold}-{high_threshold} 之间的像素")
    
    # 创建亮度掩码
    _, high_mask = cv2.threshold(img_gray, high_threshold, 255, cv2.THRESH_BINARY)
    _, low_mask = cv2.threshold(img_gray, low_threshold, 255, cv2.THRESH_BINARY)
    target_region_mask = cv2.bitwise_and(low_mask, cv2.bitwise_not(high_mask))
    
    # 应用亮度过滤
    img_filtered = cv2.bitwise_and(img_gray, img_gray, mask=target_region_mask)
    
    # 3. 添加5像素宽蒙版以滤除周边低亮轮廓
    # 创建膨胀核（5像素宽）
    kernel_5px = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # 对高亮区域进行膨胀，扩大5像素
    expanded_high_mask = cv2.dilate(high_mask, kernel_5px, iterations=1)
    
    # 创建新的掩码：排除膨胀后的高亮区域及其周围5像素
    # 先创建排除高亮区域的掩码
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
        print("警告：没有找到目标区域像素")
    
    # 5. 形态学处理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    img_morph = cv2.morphologyEx(img_enhanced, cv2.MORPH_CLOSE, kernel)
    img_morph = cv2.morphologyEx(img_morph, cv2.MORPH_OPEN, kernel)
    
    # 6. 霍夫圆检测
    min_radius = int(min(height, width) * 0.2)
    max_radius = int(min(height, width) * 0.4)
    
    print(f"检测半径范围: {min_radius} - {max_radius}")
    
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
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        print(f"检测到 {len(circles[0])} 个圆")
        
        # 选择最接近图像中心的圆
        image_center = (width // 2, height // 2)
        distances = []
        for i in circles[0, :]:
            center = (i[0], i[1])
            distance = np.sqrt((center[0]-image_center[0])**2 + (center[1]-image_center[1])**2)
            distances.append(distance)
        
        closest_idx = np.argmin(distances)
        final_center = (circles[0, closest_idx, 0], circles[0, closest_idx, 1])
        print(f"选择最接近图像中心的圆: {final_center}")
    else:
        # 备用方法：使用轮廓分析
        print("霍夫圆检测未成功，使用轮廓分析")
        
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
                print(f"使用轮廓质心: {final_center}")
            else:
                final_center = (width // 2, height // 2)
                print("使用图像中心作为圆心")
        else:
            final_center = (width // 2, height // 2)
            print("使用图像中心作为圆心")
    
    # 8. 可视化结果
    result_img = img_original.copy()
    
    # 绘制检测到的圆
    if circles is not None:
        for i in circles[0, :]:
            cv2.circle(result_img, (i[0], i[1]), i[2], (0, 255, 0), 1)
            cv2.circle(result_img, (i[0], i[1]), 2, (0, 0, 255), -1)
    
    # 绘制最终圆心
    cv2.circle(result_img, final_center, 3, (255, 0, 0), -1)
    cv2.circle(result_img, final_center, 8, (255, 0, 0), 1)
    
    # 添加坐标文本
    text = f"Center: ({final_center[0]}, {final_center[1]})"
    cv2.putText(result_img, text, (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    
    # 9. 增强可视化 - 显示5像素蒙版效果
    # 准备调试图像
    def prepare_debug_image(img, is_mask=False):
        """准备调试图像用于显示"""
        if is_mask:
            result = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
            result = result.astype(np.uint8)
        else:
            if img.dtype != np.uint8:
                result = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
                result = result.astype(np.uint8)
            else:
                result = img.copy()
        return result
    
    # 创建蒙版可视化
    # 显示原高亮区域、膨胀后的高亮区域和最终掩码
    debug_img1 = prepare_debug_image(high_mask, is_mask=True)
    debug_img2 = prepare_debug_image(expanded_high_mask, is_mask=True)
    debug_img3 = prepare_debug_image(combined_mask, is_mask=True)
    
    # 调整图像尺寸确保一致
    debug_height = height
    debug_width = width
    
    debug_img1 = cv2.resize(debug_img1, (debug_width, debug_height))
    debug_img2 = cv2.resize(debug_img2, (debug_width, debug_height))
    debug_img3 = cv2.resize(debug_img3, (debug_width, debug_height))
    
    # 水平堆叠图像
    mask_debug_combined = np.hstack([debug_img1, debug_img2, debug_img3])
    
    # 转换为3通道以便彩色显示
    if len(mask_debug_combined.shape) == 2:
        mask_debug_display = cv2.cvtColor(mask_debug_combined, cv2.COLOR_GRAY2BGR)
    else:
        mask_debug_display = mask_debug_combined
    
    # 显示处理流程
    debug_img4 = prepare_debug_image(img_gray)
    debug_img5 = prepare_debug_image(img_enhanced_filtered)
    debug_img6 = prepare_debug_image(img_enhanced)
    
    debug_img4 = cv2.resize(debug_img4, (debug_width, debug_height))
    debug_img5 = cv2.resize(debug_img5, (debug_width, debug_height))
    debug_img6 = cv2.resize(debug_img6, (debug_width, debug_height))
    
    process_debug_combined = np.hstack([debug_img4, debug_img5, debug_img6])
    
    if len(process_debug_combined.shape) == 2:
        process_debug_display = cv2.cvtColor(process_debug_combined, cv2.COLOR_GRAY2BGR)
    else:
        process_debug_display = process_debug_combined
    
    # 放大显示
    scale = 3
    display_width = debug_width * 3 * scale
    display_height = debug_height * scale
    
    # 创建可调整大小的窗口
    cv2.namedWindow('5像素蒙版效果', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('5像素蒙版效果', display_width, display_height)
    cv2.imshow('5像素蒙版效果', mask_debug_display)
    
    cv2.namedWindow('处理流程', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('处理流程', display_width, display_height)
    cv2.imshow('处理流程', process_debug_display)
    
    return final_center, result_img

def main():
    image_path = "./crop/cropped_1.jpg"
    
    try:
        # 检测圆心
        center, result_img = detect_target_center(image_path)
        
        if center is not None:
            print(f"\n最终检测到的圆心坐标: ({center[0]}, {center[1]})")
            
            # 显示结果
            cv2.namedWindow('检测结果', cv2.WINDOW_NORMAL)
            result_resized = cv2.resize(result_img, (116 * 3, 107 * 3))
            cv2.imshow('检测结果', result_resized)
            
            print("按任意键关闭窗口...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # 保存结果
            save_path = os.path.join(output_dir, "circle_detection_with_5px_mask.jpg")
            cv2.imwrite(save_path, result_img)
            print(f"结果已保存为: {save_path}")
        else:
            print("检测失败")
            
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()