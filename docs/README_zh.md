### 批处理脚本说明

---

### 1. 图像预处理脚本：`scripts/batch_process.py`

**功能**：  
对一个批次的原始大图做透视校正 + 裁剪，输出 `cropped` / `warped` 两套图像，用于后续均匀性分析。

**目录约定（示例）**：

- 批次根目录：`第x批次/`
  - `ori/`：原始图像（按子文件夹 1、2、…、N 分，N 由配方数决定）
  - `cropped/`：本脚本输出的小图（保持子目录结构）
  - `warped/`：透视校正后的图（保持子目录结构）
  - `mask/`：掩膜（mask），结构与 `cropped` 对应
  - `uni/`：均匀性热力图输出（后面脚本生成）
  - `配方表.png`：会被自动忽略

**目录结构示意（以 `data/氧化物/第1批次` 为例，请严格按照以下格式放置文件）**：

```text
data/
└─ 氧化物/
   └─ 第1批次/
├─ ori/                  # 显微镜扫描原图
│  ├─ 1/
│  │  ├─ 202603150101.jpg
│  │  ├─ 202603150102.jpg
│  │  └─ ...
│  ├─ 2/
│  └─ ... (一直到 N/，N 取决于配方数量)
├─ cropped/              # batchProcess 生成的切割小图
│  ├─ 1/
│  │  ├─ 202603150101.jpg
│  │  ├─ 202603150102.jpg
│  │  └─ ...
│  ├─ 2/
│  └─ ...
├─ warped/               # batchProcess 生成的透视校正图
│  ├─ 1/
│  ├─ 2/
│  └─ ...
├─ mask/                 # 手工标注的掩膜，结构与 cropped 对应
│  ├─ 1/
│  │  ├─ 202603150101.png
│  │  ├─ 202603150102.png
│  │  └─ ...
│  ├─ 2/
│  └─ ...
├─ uni/                  # 均匀性热力图和汇总 CSV
│  ├─ 1/
│  │  ├─ 202603150101_heatmap.png
│  │  ├─ 202603150102_heatmap.png
│  │  └─ ...
│  ├─ 2/
│  ├─ ...
│  └─ metrics_summary.csv
└─ 配方表.png
```

如果习惯看图片示意，也可以参考下面的结构示意图（与上面文字一致）：

![项目目录结构示意](assets/文件结构.jpg)

**关键行为**：

- 递归遍历输入目录下所有子文件夹。
- 对每张图：
  - 灰度化 + 三角阈值二值化。
  - 找最大轮廓做透视校正，得到 `warped`。
  - 切右侧一定比例（`--right-cut`），再裁掉固定边缘（左、上、下）。
- 自动跳过：文件名为 `配方表.png`。
- 输出：
  - `warped`：与输入目录同级，保留子目录结构。
  - `cropped`：与输入目录同级，保留子目录结构。

**常用命令**（在工程根目录执行）：

- 处理 `data/氧化物/第1批次`（默认会自动用 `data/氧化物/第1批次/ori` 作为输入，输出到与 `ori` 同级）：

```bash
cd /Users/fengxiaolong/Downloads/迭代数据/氧化物
python3 scripts/batch_process.py -i data/氧化物/第1批次
```

- 指定任意目录为输入，输出仍放到该目录同级的 `warped`/`cropped`：

```bash
python3 scripts/batch_process.py -i path/to/your_batch
```

---

### 2. 均匀性 + 热力图脚本：`scripts/batch_metrics.py`

**功能**：  
批量计算镀膜均匀性指标，并为每张图生成热力图，结果输出到 `uni` 目录，同时写出一个汇总 CSV。

**目录约定（默认）**（以 `--batch-root data/氧化物/第1批次` 为例）：

- `data/氧化物/第1批次/cropped/`：输入图像（已裁剪小图，结构 1..N）
- `data/氧化物/第1批次/mask/`：同结构的 mask，黑色像素 = 镀膜区域
- `data/氧化物/第1批次/uni/`：输出热力图 + 汇总 CSV

**mask 来源与匹配规则**：

- 推荐的 mask 生成方式：
  - 将 `cropped` 目录中的图像上传到在线标注平台 [CVAT](https://www.cvat.ai/)；
  - 在 CVAT 中进行语义分割标注（例如将镀膜区域标注为特定前景，导出后再转换为“镀膜=纯黑(0)”的 mask）；
  - 标注完成后，从 CVAT 导出掩膜图像，按与 `cropped` 完全一致的子目录结构和文件名（仅后缀变为 `.png` 等）放入 `mask` 目录。

  标注具体操作流程示意（动图）：

  ![mask 标注过程示意](assets/标注过程.gif)

- 匹配规则（脚本内部逻辑）：
  - 遍历 `cropped` 下所有图片（`*.jpg`/`*.png` 等）。
  - 对于一张图 `cropped/5/202603150501.jpg`：
    - 在 `mask/5/` 下寻找同名 stem 的文件（优先 `.png`）：  
      `mask/5/202603150501.png` 等。
  - 如果找到 mask：
    - 读取 mask，黑色像素为镀膜区域。
  - 如果找不到 mask：
    - 视为 “整幅图都是镀膜区域”（全 True 的掩膜）。

**输出内容**：

- 热力图 PNG：  
  - 输入：`data/氧化物/第1批次/cropped/5/202603150501.jpg`  
  - 输出：`data/氧化物/第1批次/uni/5/202603150501_heatmap.png`
- 汇总 CSV：  
  - `data/氧化物/第1批次/uni/metrics_summary.csv`  
  - 每行包含：id、图像相对路径、mask 模式（`mask` / `full_image`）、热力图相对路径、镀膜像素数、`mu_raw`、`mu_used`、`sigma_used`、`U`、错误信息等。

**常用命令**：

- 对 `data/氧化物/第1批次` 跑全量（默认 `cropped` + `mask` + `uni` 结构）：

```bash
cd /Users/fengxiaolong/Downloads/迭代数据/氧化物
python3 scripts/batch_metrics.py --batch-root data/氧化物/第1批次
```

- 先测试少量图（调试用）：

```bash
python3 scripts/batch_metrics.py --batch-root data/氧化物/第1批次 --limit 10 --progress-every 1
```

- 覆盖默认目录（例如换成别的批次名称或结构）：

```bash
python3 scripts/batch_metrics.py \
  --batch-root data/氧化物/第X批次 \
  --ori-root data/氧化物/第X批次/cropped \
  --mask-root data/氧化物/第X批次/mask \
  --uni-root data/氧化物/第X批次/uni
```

---

### 3. 推荐使用顺序

1. **预处理大图**（透视 + 裁剪，得到 `cropped`）：  
   ```bash
   python3 scripts/batch_process.py -i data/氧化物/第1批次
   ```

2. **在 `cropped + mask` 基础上做均匀性分析 + 热力图输出到 `uni`**：  
   ```bash
   python3 scripts/batch_metrics.py --batch-root data/氧化物/第1批次
   ```

---

### 4. 步骤说明（简版）

1. 首先将显微镜扫描的原图 `ori` 按固定格式放在 `第x批次` 目录下。  
2. 运行 `batchProcess.py`，会生成：
   - `cropped`（切割图）
   - `warped`（透视变换图）
3. 如果是手工标注，需要将手工标注的 mask 按固定格式放在 `mask` 目录下。  
4. 运行 `batch_metrics.py`。  
5. 在 `uni` 文件夹下会生成：
   - 覆盖率热力图
  - 对应的总结表格 `metrics_summary.csv`（包含覆盖率和均匀性）

