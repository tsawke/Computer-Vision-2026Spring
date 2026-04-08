# Assignment 1 实现过程说明 (Implementation Process)

## 文档目的 (Purpose)

这份文档的目标，不是简单复述“最后有哪些文件”，而是把这次 `Project 1` 从审查、实现、补强、生成结果、写报告、到整理提交目录的完整过程全部写清楚。你之后如果要做以下事情，都可以直接参考这份文档：

- 理解当前版本到底是怎么实现的 (implementation)
- 判断哪些改动属于“核心逻辑” (core logic)，哪些属于“结果生成” (result generation)
- 继续调 `cutoff`、换图片对 (image pairs)、加 bonus、删 bonus
- 精简提交目录 (submission folder)
- 回滚到更朴素的版本，或者进一步增强为更完整的版本

这份文档默认以当前工作区中的两个目录为核心：

- `assignment1_submission/`
- `assignment1_submit_ready/`

其中：

- `assignment1_submission/` 是我完整实现与构建时使用的工程目录 (working submission project)
- `assignment1_submit_ready/` 是额外复制出来的、更加干净的独立提交目录 (clean standalone submission folder)

---

## 一、总体目标 (Overall Goal)

这次 Proj 的最终目标，不是只把 `student_code.py` 里的两个函数补出来，而是把整份作业整理成一个“可讲清楚、可复现、可提交”的完整版本。具体包括：

1. 完成基础要求 (required tasks)
2. 满足 notebook 中的演示要求 (notebook requirements)
3. 尽量覆盖 bonus 方向 (bonus directions)
4. 生成结果图 (result images)
5. 生成书面报告 (writeup / report)
6. 输出最终可交的目录与压缩包 (submission package)

因此整个实现最后分成了四层：

- 核心算法层 (core algorithm layer)
- 工具与兼容层 (utility / compatibility layer)
- 结果生成层 (result generation layer)
- 打包与提交层 (packaging layer)

---

## 二、最开始做了什么 (Initial Audit)

在真正写代码前，我先做的是“审查” (audit)，而不是直接改代码。原因很简单：如果不先搞清楚原始 skeleton、PDF 要求、notebook 要求、submission 结构要求，很容易出现“函数写对了，但整体提交不完整”的问题。

### 2.1 审查了哪些内容

最开始主要检查了下面几类内容：

- 原始骨架代码 (starter skeleton) 在 `Assignment-1/`
- 你已经写过的提交目录 (current submission) 在 `assignment1_submission/`
- 两个 notebook：
  - `proj1.ipynb`
  - `proj1_test_filtering.ipynb`
- 已经存在的 `results/`
- `writeup.md`
- 打包脚本 `zip_submission.py`
- PDF 作业要求 `Assignment 1.pdf`

### 2.2 审查后的结论

初步审查后，得出的判断是：

1. 你的核心函数已经有一个能工作的版本，但还需要确认兼容性 (portability)
2. notebook 虽然有结果文件，但 cell 输出 (outputs) 当时并没有全部执行回写
3. `writeup.md` 太短，不够像一份完整报告 (professional report)
4. bonus 的想法是有空间的，但需要一套统一的生成脚本，否则会非常零散
5. 最终提交需要一个更“干净”的目录，而不是把所有开发辅助文件都塞进去

这一步非常关键，因为它决定了后面不是只改一个函数，而是要把整套流程补齐。

---

## 三、核心算法实现 (Core Algorithm Implementation)

这一层的目标是：把评分真正会看的算法部分做扎实。

核心文件是：

- `assignment1_submission/code/student_code.py`
- `assignment1_submit_ready/code/student_code.py`

### 3.1 为什么重写 `my_imfilter()` 而不是只保留原版

原本已经有一个使用 `sliding_window_view` 的版本。它本身思路没有错，但我最终还是把它改成了更朴素、兼容性更强的实现，原因有三个：

1. `sliding_window_view` 对 NumPy 版本 (NumPy version) 有要求
2. 某些课程环境 (course environment) 可能没有完全一致的库版本
3. 对于 TA 来说，显式的 NumPy 滑窗加累加更容易审阅 (easier to review)

所以最后采用的是：

- 对图像做零填充 (zero padding)
- 只在 filter 的两个维度上循环
- 对整张图像的对应窗口用向量化 (vectorization) 累加

这样做的优点：

- 没有调用任何被怀疑“代做卷积”的现成函数 (forbidden helper)
- 支持灰度图 (grayscale) 和 RGB 图
- 支持任意奇数尺寸 filter (odd-sized filter)
- 保持输出尺寸不变 (same-size output)
- 行为和 notebook 预期一致

### 3.2 `my_imfilter()` 的具体实现步骤

最终逻辑可以概括为：

1. 把输入图像转成 `numpy array`
2. 统一把灰度图扩成 `(H, W, 1)`，避免后续分支太多
3. 检查 filter 是否是二维 (2D filter)
4. 根据 filter 尺寸计算 padding 大小
5. 用 `np.pad()` 做零填充 (zero padding)
6. 新建 `filtered_image`
7. 双层循环遍历 filter 的每个位置 `(row, col)`
8. 取出 padded image 中对应的整块区域
9. 做 `weight * patch` 的逐块累加
10. 如果原图是灰度图，再把 channel 维压回去
11. 如果原图是浮点 (float)，输出转回原 dtype

这里特别注意了一点：

- 该实现是“相关” (correlation)，不是严格翻转 kernel 的“卷积” (convolution)

原因是 starter notebook 用的思路本身更接近 OpenCV 的 `filter2D()` 行为，而不是数学上必须翻核的版本。对这次作业来说，和 notebook 预期一致比坚持教科书定义更重要。

### 3.3 `_normalize_image()` 的作用

我另外加了一个私有辅助函数 `_normalize_image()`。

它的作用是：

- 如果输入是 `(H, W)`，自动扩成 `(H, W, 1)`
- 如果输入已经是 `(H, W, C)`，原样返回
- 如果输入维度不合法，抛出异常 (raise error)

这个函数的意义不在“功能更强”，而在“减少主函数里的分支噪音” (reduce branching noise)。这样 `my_imfilter()` 本体会更清晰。

### 3.4 `create_hybrid_image()` 的实现

这个函数保持了最标准、最符合作业定义的写法：

- `low_frequencies = my_imfilter(image1, filter)`
- `high_frequencies = image2 - my_imfilter(image2, filter)`
- `hybrid_image = np.clip(low_frequencies + high_frequencies, 0, 1)`

这里刻意保留了一个重要策略：

- 只对最终 hybrid image 做裁剪 (clip)

而不是提前把 `high_frequencies` 裁掉。因为高频成分本来就允许包含负值，若过早裁剪，会破坏高频信息。

---

## 四、工具与兼容层实现 (Utility and Compatibility Layer)

核心文件是：

- `assignment1_submission/code/utils.py`
- `assignment1_submit_ready/code/utils.py`

### 4.1 为什么要重写 `utils.py`

原 starter 版本依赖 `cv2` (OpenCV)。但在实际环境检查时发现：

- 某些本地 Python 环境没有 `cv2`
- notebook 环境和命令行环境并不完全一致

为了避免“notebook 能跑、脚本不能跑”或者反过来的问题，最后决定把 `utils.py` 改成主要依赖：

- `numpy`
- `PIL` / `Pillow`

这样环境依赖更少，迁移性 (portability) 更强。

### 4.2 `load_image()` 的调整

`load_image()` 最后使用的是：

- `PIL.Image.open()`
- `.convert("RGB")`
- 再转成 `[0, 1]` 范围的 `float32`

这样做有两个目的：

1. 消除 BGR / RGB 的歧义 (color order ambiguity)
2. 确保后续所有处理都基于统一的浮点图像表示 (single precision float image)

### 4.3 `save_image()` 的调整

`save_image()` 也改成了纯 `PIL` 路线。

关键点有：

- 自动创建父目录 (mkdir parents)
- 把 `[0, 1]` 浮点图转回 `uint8`
- 根据后缀决定格式，如 `.jpg -> JPEG`

后来还做了一次增强，是因为在 Windows 环境里直接覆盖文件偶尔会有权限问题 (permission issue)。所以最终版本对某些图像保存逻辑使用了更稳的文件写入方式。

### 4.4 路径解析 `resolve_path()`

这一块是为了让代码脱离原始 `Assignment-1/` 目录以后仍然能工作。

它会尝试多个候选路径 (candidate paths)，例如：

- 直接路径
- 当前工作目录下的路径 (cwd-relative)
- 当前代码目录下的路径
- 父目录下的路径
- fallback 到原 starter `Assignment-1/data/`

这一步的目的非常实际：

- 让 `assignment1_submission/` 可以自己工作
- 让 `assignment1_submit_ready/` 也能自己工作
- 即使用户从不同工作目录运行，也更不容易找不到图像文件

### 4.5 额外补上的工具函数

为了让结果生成脚本更统一，我还补了几个 helper：

- `gaussian_vector()`
- `gaussian_kernel()`
- `resize_image()`
- `vis_hybrid_image()`
- `im_range()`

这些函数分别承担：

- 构造高斯核 (Gaussian kernel)
- 生成 1D / 2D blur filter
- 使用 `PIL` 做图像缩放 (resize)
- 生成多尺度 hybrid 视图 (multi-scale visualization)
- 把可视化结果重新映射到 `[0, 1]`

---

## 五、notebook 同步与修正 (Notebook Synchronization)

涉及文件：

- `proj1.ipynb`
- `proj1_test_filtering.ipynb`

并且这两份在多个目录下都做过同步：

- `Assignment-1/code/`
- `assignment1_submission/code/`
- `assignment1_submit_ready/code/`

### 5.1 为什么 notebook 要改

原因不是“为了好看”，而是为了保证以下几点：

1. notebook 里的展示逻辑和最终保存逻辑一致
2. notebook 里的依赖和实际代码依赖一致
3. TA 打开 notebook 时能直接理解你做了什么
4. notebook 结果与 `results/` 里的文件对应得上

### 5.2 `proj1.ipynb` 里改了什么

主要改动有：

- 增加 TA 说明 (Notes for the TAs)
- 去掉依赖 `cv2` 的滤波核构造方式
- 改成调用 `gaussian_kernel()`
- 修正高频图可视化方式：
  - 显示时使用 `high_frequencies + 0.5`
  - 保存时也显式保存可视化版本
- 保留原本 dog/cat 的必做流程
- 在 notebook 后半部分追加 bonus 展示

### 5.3 `proj1_test_filtering.ipynb` 里改了什么

主要改动有：

- 把 `cv2.resize()` 改成 `resize_image()`
- 把大高斯核构造改成纯 NumPy / helper 路线
- 加了一个慢速参考实现 (slow reference implementation)
- 额外补了一个小 patch 的数值校验 (reference check)

这样 notebook 不只是“看起来有图”，而是：

- 有基础 sanity checks
- 有慢速对照
- 有可保存的结果

### 5.4 notebook 执行与回写

后续还做了一件事：

- 用 `jupyter nbconvert --execute --inplace` 执行并回写 notebook 输出

这个过程在 Windows 上遇到过权限问题，最后通过设置：

- `JUPYTER_ALLOW_INSECURE_WRITES=true`

才让 notebook 成功写回输出。  
这一步的意义是：最终 notebook 不只是“有代码”，而是“已经带着运行结果”。

---

## 六、为什么要加结果生成脚本 (Why Add Result Generation Scripts)

这是后面用户专门问过的问题，所以这里单独解释。

涉及文件：

- `assignment1_submission/code/generate_results.py`
- `assignment1_submit_ready/code/generate_results.py`
- `pair_manifest.json`

### 6.1 不加脚本会有什么问题

如果完全不写统一脚本，而是只靠 notebook 手动导出，会有几个问题：

1. 每一对图像的 low/high/hybrid/scales 都要手动跑
2. bonus 的 cutoff sweep 很难系统化
3. report 里需要的图会分散在不同 cell 里
4. 想重复生成结果时容易漏步骤
5. 很难形成一个“可复现流程” (reproducible pipeline)

### 6.2 最终脚本承担了什么职责

`generate_results.py` 最终承担的是：

- 读取 pair manifest
- 生成五组 starter pair 结果
- 生成两组 custom pair 结果
- 生成 cutoff sweep 图
- 生成 filtering overview 图
- 生成 runtime / validation 图
- 生成 writeup markdown

也就是说，它是整个结果层的总入口 (result pipeline entry point)。

---

## 七、pair manifest 的设计 (Pair Manifest Design)

文件：

- `pair_manifest.json`

### 7.1 为什么要有 manifest

如果把所有 pair 信息硬编码在多个脚本和 notebook 里，会导致：

- cutoff 改起来不方便
- image1 / image2 容易同步出错
- report 和结果生成容易对不上

所以最终把每个 pair 的信息集中到一个 manifest：

- `name`
- `title`
- `kind`
- `image1`
- `image2`
- `cutoff`
- `note`

### 7.2 manifest 的意义

它让以下改动变得简单：

- 改某一对图的 cutoff
- 换一对图像
- 加一组新的 bonus pair
- 调整 report 中的文字说明

换句话说，manifest 是“实验配置层” (experiment configuration layer)。

---

## 八、bonus 的实现思路 (Bonus Strategy)

bonus 方向最后主要覆盖了三类：

1. 自定义图片对 (custom image pairs)
2. 参数调优分析 (parameter tuning analysis)
3. 多实现/速度比较 (implementation comparison)

### 8.1 自定义图片对为什么没有用外部下载图片

理论上，完全可以从外部收集图像。但在这次环境里，网络与依赖并不稳定，而且外部图片还会带来：

- 版权或来源问题 (source / license issue)
- 对齐难度大
- 提交时必须额外管理资源文件

所以最后选了一个更稳妥的方案：

- 用程序绘制 (programmatically draw) 两组自定义图像

这样做的优点：

- 完全自包含 (self-contained)
- 可控对齐 (controllable alignment)
- 容易复现
- 提交时不会缺外部资源

### 8.2 最终的 custom pairs

最后生成了两组：

1. 正脸人像对 (frontal portrait pair)
   - calm portrait
   - surprised portrait

2. 侧视交通工具对 (side-profile vehicle pair)
   - tram
   - sports car

这些图像存放在：

- `code/custom_data/`

### 8.3 为什么这些 pair 合适

它们符合 hybrid image 的基本规律：

- 大轮廓 (coarse structure) 对齐
- 局部细节 (fine details) 明显不同

例如：

- 人脸对中，脸型轮廓接近，但眼镜、眉毛、嘴部差异明显
- 车辆对中，轮子锚点 (wheel anchors) 对齐，但车身细节完全不同

---

## 九、cutoff sweep 是怎么做的 (Cutoff Sweep Process)

### 9.1 cutoff 的本质

`cutoff_frequency` 决定的是：

- `image1` 中有多少内容被保留为低频 (low frequency)
- `image2` 中有多少内容被保留为高频 (high frequency)

它没有唯一标准答案，核心是感知效果 (perceptual quality)。

### 9.2 sweep 的实现方式

最终对每一组 pair 都扫了一遍：

- `3, 4, 5, 6, 7, 8, 9, 10`

每个 cutoff 都会生成：

- hybrid image
- hybrid scales

然后把这些结果拼成 sweep 图：

- `*_cutoff_sweep.jpg`

### 9.3 为什么还额外做了 `cutoff_sweep_compact.jpg`

因为每一组都给一张 sweep 图，会很多。  
所以又额外做了一张紧凑版对比图 (compact comparison)：

- `cutoff_sweep_compact.jpg`

它主要用于报告中快速说明：

- cutoff 小时高频更强
- cutoff 大时低频更早主导

### 9.4 如何判断最后选哪个 cutoff

最后实际选值依据的是：

- 近看时能看出第二张图的细节 (near-view identity)
- 缩小时能切换到第一张图的整体轮廓 (far-view identity)
- 不要有严重双影 (ghosting)
- 不要过糊 (over-blur)

这些最终选值都记录在：

- `pair_manifest.json`
- `pair_cutoff_summary.csv`

---

## 十、过滤器正确性与速度验证 (Correctness and Runtime Validation)

### 10.1 为什么要有慢速参考实现

单纯看结果图很容易“看起来对”，但数学上不一定对。  
所以额外写了一个慢速参考实现：

- `slow_reference_filter()`

它使用真正的逐像素循环 (nested loops) 去做 correlation。

### 10.2 它被用来做什么

它主要用于两件事：

1. 正确性验证 (correctness validation)
2. 速度比较 (runtime comparison)

### 10.3 正确性验证怎么做

构造几类随机测试：

- grayscale + 非方形核 (non-square kernel)
- RGB + 非方形核
- RGB + 1xN 高斯核
- RGB + Nx1 高斯核

然后比较：

- `my_imfilter()`
- `slow_reference_filter()`

记录：

- 最大绝对误差 (max absolute error)

最后结果写入：

- `filter_validation_summary.csv`

### 10.4 速度比较怎么做

又构造了几组 benchmark：

- `RGB 9x9 on 96x96`
- `RGB 13x13 on 128x128`

分别测：

- final implementation
- slow reference

记录：

- fast time
- slow time
- speedup
- max abs. error

结果输出为：

- `filter_runtime_summary.csv`
- `filter_runtime_comparison.png`

这样报告里就不仅能说“我写出来了”，还能说“它为什么是合理且高效的”。

---

## 十一、报告生成过程 (Writeup Generation)

### 11.1 为什么原来的 `writeup.md` 不够

最开始的 `writeup.md` 更像一个简短说明，不像正式报告。  
它的问题主要是：

- 太短
- 缺少分析 (analysis)
- 缺少 bonus 说明
- 缺少验证过程
- 更像文件清单，不像论述型报告

### 11.2 最终的 writeup 包含哪些内容

最后的 `writeup.md` 包含这些板块：

1. 实现概述 (implementation overview)
2. filtering tests
3. hybrid results
4. bonus: custom pairs and cutoff tuning
5. runtime / reference comparison
6. conclusions

### 11.3 报告如何生成 PDF

最初计划是：

- 先用 `pandoc` 生成 HTML
- 再用 headless browser 打印成 PDF

但在实际环境里，Chrome / Edge 的 headless 打印路径并不总是稳定，会出现：

- crashpad 权限错误
- headless 打印成功退出但没落 PDF

所以后来在 `build_submission.py` 里增加了一个 fallback：

- 如果浏览器方式失败，就用 `PIL` 把 markdown 渲染成多页 PDF (markdown-to-PDF fallback renderer)

这就是为什么 `build_submission.py` 看起来比普通作业脚本更复杂。  
它是在为“环境不稳定时仍然落地生成 PDF”服务。

---

## 十二、打包脚本与提交结构 (Packaging and Submission Structure)

涉及脚本：

- `build_submission.py`
- `zip_submission.py`

### 12.1 为什么要做“构建脚本” (build script)

因为最终不仅仅要 zip 一下代码，而是要把这些步骤串起来：

1. 生成或更新结果图
2. 更新 markdown 报告
3. 生成 PDF 报告
4. 打出最终 zip

所以 `build_submission.py` 是“构建整个提交物”的脚本 (submission build pipeline)。

### 12.2 为什么还保留单独的 `zip_submission.py`

因为有时你并不想每次都重跑结果生成，只想：

- 用现成的 code + results 重新打一个 zip

这时 `zip_submission.py` 更轻量。

### 12.3 打包时排除了什么

最终打包逻辑会跳过：

- `__pycache__/`
- `.ipynb_checkpoints/`
- `.jupyter_*`
- `writeup.html`
- `*_test.pdf`
- `_copy` 之类测试残留

这么做的目的是避免：

- zip 里有无关文件
- 提交目录显得脏乱
- TA 解压后看到一堆不需要的开发副产物

---

## 十三、为什么后来又复制出 `assignment1_submit_ready/`

这是后面根据你的需求额外做的。

原因是你明确希望得到一份：

- 真正需要提交的部分
- 独立目录
- 干净版本

于是额外从 `assignment1_submission/` 中抽取并复制出：

- `assignment1_submit_ready/`

它包含：

- `code/`
- `data/`
- `results/`
- `zip_submission.py`

但不包含：

- 构建脚本
- 缓存目录
- HTML / CSS 中间产物
- 测试残留

这个目录的定位就是：

- 更适合直接交
- 更适合你后续自己做局部修改

---

## 十四、后续又做了哪些风格整理 (Style Cleanup)

最后你又提出一个具体要求：

- 把整个目录里所有 `.py` 统一成 4-space indent

于是后面做了统一格式化：

- 使用 `ruff format`

格式化范围覆盖了：

- 根目录独立 `.py`
- `Assignment-1/`
- `assignment1_submission/`
- `assignment1_submit_ready/`

这样做的意义是：

- 代码风格一致 (consistent style)
- 阅读更轻松
- 后续 diff 更清楚

---

## 十五、如果你现在要改代码，应该从哪里下手 (Where to Modify Next)

这一部分最重要，因为你说希望“详细了解整个过程并作出针对修改”。

### 15.1 如果你要改核心算法

改这里：

- `code/student_code.py`

通常你会改：

- padding 策略 (padding strategy)
- correlation / convolution 定义
- dtype 处理
- 速度实现方式

### 15.2 如果你要改图像读取、保存或 resize

改这里：

- `code/utils.py`

通常你会改：

- path resolution
- image load/save backend
- resize strategy
- Gaussian kernel construction

### 15.3 如果你要改某对图的 cutoff

改这里：

- `code/pair_manifest.json`

最常改字段：

- `cutoff`
- `note`

### 15.4 如果你要加一组新的 pair

步骤是：

1. 把图片放到：
   - `data/` 或 `code/custom_data/`
2. 在 `pair_manifest.json` 里新增一条配置
3. 重新运行结果生成脚本

### 15.5 如果你要改 bonus 图的排版或可视化

改这里：

- `code/generate_results.py`

通常会涉及：

- `_labeled_tile()`
- `_stack_rows()`
- `build_cutoff_sweeps()`
- `build_pair_results()`

### 15.6 如果你要改报告内容

有两个入口：

1. 直接改 `results/writeup.md`
2. 改 `generate_results.py` 里 `build_markdown_report()`

如果你希望“重建时自动更新报告”，就改脚本。  
如果你只想手工润色当前报告，就直接改 markdown。

### 15.7 如果你要改打包内容

改这里：

- `zip_submission.py`
- 如果你还在完整工程目录中，也可以改 `build_submission.py`

通常你会改：

- 哪些文件要包含
- 哪些文件要跳过
- zip 的命名方式

---

## 十六、如果你想进一步简化项目 (How to Simplify)

如果你觉得现在工程化程度太高，可以做以下精简：

### 16.1 最小提交版 (Minimal Submission)

保留：

- `code/student_code.py`
- `code/utils.py`
- 两个 notebook
- `results/`
- `writeup.pdf`

删除：

- `generate_results.py`
- `build_submission.py`
- `pair_manifest.json`
- bonus 辅助分析图

优点：

- 目录更简单

缺点：

- 很难复现所有结果

### 16.2 折中版 (Balanced Version)

保留：

- `generate_results.py`
- `pair_manifest.json`
- `code/custom_data/`

删除：

- `build_submission.py`

优点：

- 结果仍然可复现
- 又不会显得太“工程化”

### 16.3 完整工程版 (Full Pipeline Version)

保留现在的完整实现。

优点：

- 最容易复现
- 最容易继续做 bonus
- 最适合继续调整图像和参数

缺点：

- 文件更多

---

## 十七、这次实现中最重要的设计决策 (Key Design Decisions)

如果要压缩成最关键的几个决策，实际上只有这些：

1. 使用 NumPy-only 的 `my_imfilter()`，避免依赖 `sliding_window_view`
2. 使用 `PIL` 替代 `cv2` 做 I/O 与 resize
3. 用 `pair_manifest.json` 管理所有 pair 配置
4. 用 `generate_results.py` 统一生成所有结果图和分析图
5. 用程序绘制 custom pairs，确保 bonus 自包含
6. 用慢速参考实现做 correctness / runtime 验证
7. 复制出 `assignment1_submit_ready/` 作为真正干净的独立提交目录

这七点几乎决定了整个 Proj 最终为什么会长成现在这个样子。

---

## 十八、建议你接下来怎么用这份工程 (Recommended Next Steps)

如果你接下来要继续改，我建议按这个顺序：

1. 先只在 `assignment1_submit_ready/` 上做修改
2. 如果改的是算法，就改 `code/student_code.py`
3. 如果改的是 cutoff，就改 `code/pair_manifest.json`
4. 如果改的是 bonus 图排版，就改 `code/generate_results.py`
5. 改完以后重新检查 `results/`
6. 最后再重新 zip

这样做的好处是：

- 不会把原始 skeleton 弄乱
- 不会在多个目录之间改混
- 每次修改都容易定位影响范围

---

## 十九、总结 (Summary)

这次最终实现，不是单独修了某两个函数，而是把整个作业做成了一个完整提交流程：

- 算法实现 (algorithm implementation)
- 工具兼容 (tooling compatibility)
- notebook 对齐 (notebook synchronization)
- 结果批量生成 (batch result generation)
- bonus 补强 (bonus extension)
- 报告生成 (report generation)
- 提交目录整理 (submission folder cleanup)

如果你把整个工程理解成一条流水线 (pipeline)，那它的顺序就是：

1. 审查现状 (audit)
2. 实现核心函数 (core implementation)
3. 重写工具层 (utility refactor)
4. 同步 notebook
5. 生成 starter results
6. 生成 bonus results
7. 做 cutoff 和 runtime 分析
8. 产出 writeup
9. 生成 PDF
10. 整理独立提交目录
11. 统一代码风格

你之后不管是要：

- 改算法
- 改 cutoff
- 换 pair
- 删 bonus
- 重新打包

都可以沿着这条线回去找到对应入口，而不用再重新猜整个项目是怎么搭起来的。
