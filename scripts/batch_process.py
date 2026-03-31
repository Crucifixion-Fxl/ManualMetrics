import cv2
import numpy as np
import os
import sys
import argparse
from PIL import Image

# 设置更大的像素限制以处理超大图片
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(int(1e10))  # 100亿像素
# 设置 PIL 的像素限制
Image.MAX_IMAGE_PIXELS = None  # 禁用 PIL 的像素限制


def resolve_input_dir(input_arg):
    """
    解析输入目录：
    - 若 input_arg 是 1~10，则映射为批次目录：
      * 优先使用“第N批次”
      * 若不存在，则尝试使用“第一批次/第二批次/...”等中文数字形式
    - 若 input_arg 是目录名（如“第一批次”），则按原样作为批次目录
    - 若批次目录下存在 ori 子目录，则默认使用“批次目录/ori”作为实际输入目录
    """
    token = str(input_arg).strip()

    # 数字批次号映射
    batch_dir = None
    if token.isdigit():
        num = int(token)
        if 1 <= num <= 10:
            # 优先在 data/氧化物 下查找
            candidate0 = os.path.join("data", "氧化物", f"第{num}批次")
            # 形式1：第1批次
            candidate1 = f"第{num}批次"
            # 形式2：第一批次、第二批次...
            cn_nums = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]
            candidate2 = f"第{cn_nums[num - 1]}批次"
            if os.path.isdir(candidate0):
                batch_dir = candidate0
            elif os.path.isdir(candidate1):
                batch_dir = candidate1
            elif os.path.isdir(candidate2):
                batch_dir = candidate2
            else:
                # 若都不存在，默认返回 data/氧化物/第N批次
                batch_dir = candidate0
    else:
        batch_dir = token

    # 若批次目录存在且有 ori 子目录，则默认使用 ori 作为实际输入目录
    if batch_dir and os.path.isdir(batch_dir):
        ori_dir = os.path.join(batch_dir, "ori")
        if os.path.isdir(ori_dir):
            return ori_dir
        return batch_dir

    # 批次目录本身不存在时，直接返回原始 token，当作自定义路径
    return token


def process_and_crop_images(
    input_dir, 
    warped_dir, 
    cropped_dir, 
    area_threshold=100000,
    right_cut_ratio=0.5,
    trim_left=80,
    trim_top=80,
    trim_bottom=80,
    special_files=None,
    exclude_files=None,
    skip_existing=False
):
    """
    对文件夹中的图像进行处理：
    1. 读取图像并二值化（使用三角阈值法）
    2. 提取最大轮廓并做透视校正
    3. 切除右边指定比例
    4. 切除左边、上面、下面指定像素数
    5. 保存warped结果和cropped结果到不同文件夹，原图保持不变

    Args:
        input_dir (str): 输入图像文件夹
        warped_dir (str): 保存warped（透视校正后）图像的文件夹
        cropped_dir (str): 保存cropped（裁剪后）图像的文件夹
        area_threshold (int): 过滤轮廓的面积阈值
        right_cut_ratio (float): 切除右边的比例，默认0.5（50%）
        trim_left (int): 切除左边的像素数，默认80
        trim_top (int): 切除上面的像素数，默认80
        trim_bottom (int): 切除下面的像素数，默认80
        special_files (dict): 特殊文件处理配置，格式为 {filename: {scale: float}}，例如 {"0002.jpg": {"scale": 0.1}}
        exclude_files (set[str]): 要排除的文件名集合，例如 {"配方表.png"}
        skip_existing (bool): 是否跳过已存在的输出文件
    """
    os.makedirs(warped_dir, exist_ok=True)
    os.makedirs(cropped_dir, exist_ok=True)

    def order_points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s, diff = pts.sum(axis=1), np.diff(pts, axis=1)
        rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
        rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
        return rect

    # 支持的图片格式
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    
    # 默认特殊文件处理配置
    if special_files is None:
        special_files = {}
    if exclude_files is None:
        exclude_files = set()
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for root, _, files in os.walk(input_dir):
        rel_dir = os.path.relpath(root, input_dir)
        warped_subdir = warped_dir if rel_dir == "." else os.path.join(warped_dir, rel_dir)
        cropped_subdir = cropped_dir if rel_dir == "." else os.path.join(cropped_dir, rel_dir)
        os.makedirs(warped_subdir, exist_ok=True)
        os.makedirs(cropped_subdir, exist_ok=True)

        for filename in files:
            if filename in exclude_files:
                continue
            if not filename.lower().endswith(supported_formats):
                continue

            image_path = os.path.join(root, filename)
            relative_path = os.path.relpath(image_path, input_dir)
        
            # 检查是否跳过已存在的文件
            if skip_existing:
                warped_path = os.path.join(warped_subdir, filename)
                cropped_path = os.path.join(cropped_subdir, filename)
                if os.path.exists(warped_path) and os.path.exists(cropped_path):
                    skipped_count += 1
                    continue
        
            try:
                # 特殊文件处理：使用 PIL 读取并缩放
                if filename in special_files:
                    config = special_files[filename]
                    scale = config.get('scale', 1.0)
                    # 使用 PIL 读取超大图片
                    pil_image = Image.open(image_path)
                    original_width, original_height = pil_image.size
                    new_width = int(original_width * scale)
                    new_height = int(original_height * scale)
                    # 缩放图片
                    pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    # 转换为 OpenCV 格式
                    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    print(f"已将 {relative_path} 从 {original_width}x{original_height} 缩小到 {new_width}x{new_height} (scale={scale})")
                else:
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"无法读取图像: {image_path}")
                        error_count += 1
                        continue

                # === 第1步：灰度 + 二值化（三角阈值法） ===
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)

                # === 第2步：查找最大轮廓 ===
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > area_threshold]
                if not valid_contours:
                    print(f"未找到有效轮廓: {relative_path}")
                    error_count += 1
                    continue

                max_contour = max(valid_contours, key=cv2.contourArea)

                # === 第3步：拟合矩形 + 透视校正 ===
                rect = cv2.minAreaRect(max_contour)
                box = np.float32(cv2.boxPoints(rect))
                ordered_box = order_points(box)

                width  = int(np.linalg.norm(ordered_box[0] - ordered_box[1]))
                height = int(np.linalg.norm(ordered_box[0] - ordered_box[3]))

                dst_pts = np.array([
                    [0, 0],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [0, height - 1]], dtype="float32")
                M = cv2.getPerspectiveTransform(ordered_box, dst_pts)
                warped = cv2.warpPerspective(image, M, (width, height))

                # === 第4步：切除右边指定比例 ===
                total_width = warped.shape[1]
                cut_width = int(total_width * right_cut_ratio)
                cropped = warped[:, :cut_width]
                
                # === 第5步：切除左边、上面、下面指定像素数 ===
                h, w = cropped.shape[:2]
                min_height = trim_top + trim_bottom
                min_width = trim_left
                
                if h > min_height and w > min_width:
                    # 切除上面、下面、左边
                    cropped = cropped[trim_top:h-trim_bottom, trim_left:]
                else:
                    print(f"警告：{relative_path} 尺寸太小 ({w}x{h})，无法切除 (左:{trim_left}, 上:{trim_top}, 下:{trim_bottom})")

                # === 保存结果 ===
                warped_path = os.path.join(warped_subdir, filename)
                cropped_path = os.path.join(cropped_subdir, filename)
                
                cv2.imwrite(warped_path, warped)
                cv2.imwrite(cropped_path, cropped)
                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"已处理 {processed_count} 个文件...")
                    
            except Exception as e:
                print(f"处理失败 {relative_path}: {e}")
                error_count += 1
                continue
    
    print(f"\n处理完成：成功 {processed_count} 个，跳过 {skipped_count} 个，失败 {error_count} 个")


def main():
    parser = argparse.ArgumentParser(
        description='批量处理图片：二值化、透视校正、裁剪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用批次号（1~10），-i 1 => data/氧化物/第1批次（若存在 ori 子目录则默认处理该目录）
  python batchProcess.py -i 1
  
  # 直接指定批次根目录路径（若存在 ori 子目录，则默认处理 ori）
  python batchProcess.py -i data/氧化物/第1批次

  # 自定义输出目录
  python batchProcess.py -i input_dir -w warped_dir -c cropped_dir
  
  # 自定义裁剪参数
  python batchProcess.py -i input_dir -w warped_dir -c cropped_dir --right-cut 0.5 --trim-left 80 --trim-top 80 --trim-bottom 80
  
  # 指定特殊文件缩放
  python batchProcess.py -i input_dir -w warped_dir -c cropped_dir --special-file "0002.jpg:0.1"
        """
    )
    
    parser.add_argument('-i', '--input', required=True, help='输入目录或批次号（1~10）。若批次目录下含 ori 子目录，则默认处理 ori')
    parser.add_argument('-w', '--warped', default=None, help='Warped输出目录（默认: 输入目录/warped）')
    parser.add_argument('-c', '--cropped', default=None, help='Cropped输出目录（默认: 输入目录/cropped）')
    parser.add_argument('--area-threshold', type=int, default=100000, help='轮廓面积阈值（默认: 100000）')
    parser.add_argument('--right-cut', type=float, default=0.5, help='切除右边的比例（默认: 0.5，即50%%）')
    parser.add_argument('--trim-left', type=int, default=80, help='切除左边的像素数（默认: 80）')
    parser.add_argument('--trim-top', type=int, default=80, help='切除上面的像素数（默认: 80）')
    parser.add_argument('--trim-bottom', type=int, default=80, help='切除下面的像素数（默认: 80）')
    parser.add_argument('--special-file', action='append', metavar='FILENAME:SCALE', 
                       help='特殊文件处理，格式：文件名:缩放比例（可多次使用），例如：0002.jpg:0.1')
    parser.add_argument('--exclude-file', action='append', metavar='FILENAME',
                       help='排除文件名（可多次使用）。默认排除：配方表.png')
    parser.add_argument('--skip-existing', action='store_true', help='跳过已存在的输出文件')
    
    # 若没有提供命令行参数，则进入交互式模式
    if len(sys.argv) == 1:
        print("交互模式：批量图片预处理")
        print("-" * 60)
        base_root = "data"
        print(f"批次根目录基准路径固定为: {base_root}")
        print("请选择计算类型：")
        print("  1) 有机物")
        print("  2) 氧化物（默认）")
        type_choice = input("请输入选项编号 (1/2，回车默认 2): ").strip()
        if type_choice == "1":
            material = "有机物"
        else:
            material = "氧化物"
        batch_no = input("请输入批次号（例如 1 表示“第1批次”）: ").strip()
        if not batch_no.isdigit():
            raise ValueError("批次号必须是数字，例如 1、2、3 ...")
        batch_root = os.path.join(base_root, material, f"第{int(batch_no)}批次")
        print(f"将处理批次目录: {batch_root}")

        cli = [sys.argv[0], "--input", batch_root]
        args = parser.parse_args(cli[1:])
    else:
        args = parser.parse_args()
    input_dir = resolve_input_dir(args.input)

    # 若实际输入目录为 .../ori，则默认将 warped/cropped 放在其父目录（与 ori 同级）
    if os.path.basename(input_dir) == "ori":
        base_dir = os.path.dirname(input_dir)
    else:
        base_dir = input_dir

    warped_dir = args.warped if args.warped else os.path.join(base_dir, "warped")
    cropped_dir = args.cropped if args.cropped else os.path.join(base_dir, "cropped")

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    
    # 解析特殊文件配置（默认包含0002.jpg的处理）
    special_files = {"0002.jpg": {"scale": 0.1}}  # 默认特殊处理
    if args.special_file:
        special_files = {}
        for spec in args.special_file:
            try:
                filename, scale = spec.split(':')
                special_files[filename] = {'scale': float(scale)}
            except ValueError:
                print(f"警告：特殊文件格式错误 '{spec}'，应为 '文件名:缩放比例'")

    # 默认排除“配方表.png”
    exclude_files = {"配方表.png"}
    if args.exclude_file:
        exclude_files.update(args.exclude_file)
    
    print("=" * 60)
    print("批量图片处理工具")
    print("=" * 60)
    print(f"输入参数: {args.input}")
    print(f"实际输入目录: {input_dir}")
    print(f"Warped输出目录: {warped_dir}")
    print(f"Cropped输出目录: {cropped_dir}")
    print(f"轮廓面积阈值: {args.area_threshold}")
    print(f"右边切除比例: {args.right_cut * 100:.1f}%")
    print(f"裁剪参数: 左={args.trim_left}, 上={args.trim_top}, 下={args.trim_bottom}")
    if special_files:
        print(f"特殊文件处理: {special_files}")
    if exclude_files:
        print(f"排除文件: {sorted(exclude_files)}")
    if args.skip_existing:
        print("跳过已存在的文件: 是")
    print("-" * 60)
    
    process_and_crop_images(
        input_dir=input_dir,
        warped_dir=warped_dir,
        cropped_dir=cropped_dir,
        area_threshold=args.area_threshold,
        right_cut_ratio=args.right_cut,
        trim_left=args.trim_left,
        trim_top=args.trim_top,
        trim_bottom=args.trim_bottom,
        special_files=special_files if special_files else None,
        exclude_files=exclude_files,
        skip_existing=args.skip_existing
    )
    
    print("-" * 60)
    print("处理完成！")


if __name__ == "__main__":
    main()
