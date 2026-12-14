# Golden Christmas Tree 3D · Cycles V2

一束金色光带绕着粒子螺旋上升，圣诞树逐渐成形。树顶星亮起后，镜头抬高拉远，右上角逐行写出 **Merry Christmas**。

A 16-second vertical Christmas animation built with procedural particles, Blender Cycles, and FFmpeg.

<p align="center">
  <img src="preview.jpg" width="320" alt="Gold particle Christmas tree with handwritten Merry Christmas in the upper right">
</p>

输出规格为 **1080 × 1920 · 30 FPS · 480 帧 · 16 秒 · H.264 MP4**。母版为无声版，便于在发布平台单独配乐。

## 在 Colab 复现

1. 上传 `Golden_Tree_Cycles_V2.ipynb` 后选择可用的 **T4 GPU**。运行第 **1、2 节**，检测显卡，部署 Blender 4.5.3，挂载 Drive 并准备源码和调色表。
2. 运行第 **3 节**检查三张 1080p 样帧。第 **4 节**可以选跑，用于检查三段 540p 动作。
3. 重复运行第 **5 节**。每批最多 20 帧，每张完成的 PNG 都会存到 `MyDrive/Golden_Christmas_Cycles_V2/frames_1080`。新运行时先跑第 1、2 节，再续跑第 5 节，已有完整帧会自动跳过。
4. 显示 **480/480** 后运行第 **6 节**，合成右上角的手写光迹并检查视频规格。成片保存在 `MyDrive/Golden_Christmas_Cycles_V2/Golden_Christmas_Tree_Cycles_V2.mp4`。

Colab 的免费 GPU 取决于可用资源。所有帧就绪后，只需 FFmpeg 和 Python 即可合成。

## 源码

| 文件 | 用途 |
| --- | --- |
| `Golden_Tree_Cycles_V2.ipynb` | Colab 一体化入口，内嵌运行所需源码和字体 |
| `motion.py` | 粒子螺旋轨迹、相机推拉和绕拍 |
| `render_cycles.py` | Blender Cycles 渲染，支持 CUDA 和本地 CPU |
| `compose.py` | 叠加手写祝福，用 FFmpeg 导出，并用 ffprobe 校验成片 |
| `palette.R`、`palette.csv` | 金色调色表和预生成数据 |

代码使用 [MIT 许可证](LICENSE)。标题字体 Pinyon Script 使用 [SIL Open Font License 1.1](OFL-PinyonScript.txt)。
