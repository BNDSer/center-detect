import cv2
import os
import numpy as np

# 创建保存裁剪图片的目录
output_dir = "./crop"
os.makedirs(output_dir, exist_ok=True)

# 全局变量用于存储矩形框的坐标
drawing = False
ix, iy = -1, -1
fx, fy = -1, -1
cropped = False

# 鼠标回调函数
def draw_rectangle(event, x, y, flags, param):
    global ix, iy, fx, fy, drawing, cropped
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        fx, fy = x, y
        cropped = False
    
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            fx, fy = x, y
    
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y
        # 确保坐标正确（左上角和右下角）
        if ix > fx:
            ix, fx = fx, ix
        if iy > fy:
            iy, fy = fy, iy

def main():
    global ix, iy, fx, fy, cropped
    
    # 读取图片
    img_path = './dataset/images/06.jpg'
    image = cv2.imread(img_path)
    
    if image is None:
        print("错误：无法读取图片，请检查路径是否正确")
        return
    
    # 创建窗口并设置鼠标回调
    cv2.namedWindow('Image Cropper')
    cv2.setMouseCallback('Image Cropper', draw_rectangle)
    
    clone = image.copy()
    counter = 1  # 用于生成唯一文件名
    
    print("操作说明:")
    print("- 按住鼠标左键拖动框选区域")
    print("- 按 'c' 键确认裁剪并保存")
    print("- 按 'r' 键重置选择")
    print("- 按 'q' 或 ESC 键退出")
    
    while True:
        display_image = image.copy()
        
        # 如果正在绘制或已经绘制了矩形，显示矩形
        if ix != -1 and iy != -1 and fx != -1 and fy != -1:
            cv2.rectangle(display_image, (ix, iy), (fx, fy), (0, 255, 0), 2)
            
            # 显示矩形尺寸信息
            width = fx - ix
            height = fy - iy
            cv2.putText(display_image, f"{width}x{height}", (ix, iy-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imshow('Image Cropper', display_image)
        
        key = cv2.waitKey(1) & 0xFF
        
        # 按 'c' 键确认裁剪
        if key == ord('c'):
            if ix != -1 and iy != -1 and fx != -1 and fy != -1 and (fx-ix) > 0 and (fy-iy) > 0:
                # 执行裁剪操作
                cropped_image = image[iy:fy, ix:fx]
                
                # 生成唯一文件名
                filename = f"cropped_{counter}.jpg"
                save_path = os.path.join(output_dir, filename)
                
                # 保存裁剪后的图片
                cv2.imwrite(save_path, cropped_image)
                print(f"图片已保存: {save_path}")
                
                # 显示裁剪后的图片
                cv2.imshow('Cropped Image', cropped_image)
                
                counter += 1
                cropped = True
            else:
                print("错误：请先选择有效的区域")
        
        # 按 'r' 键重置选择
        elif key == ord('r'):
            image = clone.copy()
            ix, iy, fx, fy = -1, -1, -1, -1
            cropped = False
            print("选择已重置")
        
        # 按 'q' 或 ESC 键退出
        elif key == ord('q') or key == 27:
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()