# 🎞️EvoMAN🎞️

[![Arxiv](https://img.shields.io/badge/Paper-Arxiv-purple)](http://arxiv.org/abs/2612.14183)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-orange)](https://pytorch.org/)

### EvoMAN: An Evolution-Driven Memory-Augmented Network for Infrared and Visible Video Fusion

in 🎉AAAI 2027🎉

by [Enlong Wang](https://scholar.google.com/citations?user=NbgCmlUAAAAJ&hl=zh-CN), [Jiawei Li](https://scholar.google.com.hk/citations?user=xWy8RZEAAAAJ&hl=zh-CN), Yunpeng Hua, Hongwei Yu, Yudong Zhang, Yuchen Ding, Xiaowen Zhang, Wei Wang, and [Jiansheng Chen](https://scholar.google.com/citations?hl=zh-CN&user=A1gA9XIAAAAJ)

![Comparison of short-window fusion and EvoMAN's long-term memory](fig/intro.png)

### ⛪Framework

EvoMAN extracts motion cues from infrared video and estimates event-based temporal cues from visible video. It combines these cues into a joint evolution prior that guides spatial fusion and retrieves relevant features from a bounded memory bank. The model uses both current frames and historical context to fuse the video stream.

![EvoMAN architecture and memory pipeline](fig/pipeline.png)

### 🕹️Requirements

- Python 3.10
- PyTorch 2.2.2
- Torchvision 0.17.2

Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

### 📦Pretrained Models

Download the [EvoMAN pretrained weights](https://drive.google.com/file/d/1Nut6nALNsI9b3N31mpXO_3F9AOyhb42K/view?usp=sharing) and save the file as `weights/evoman.pt` in the repository.

### 🎧Dataset Setting

Organize paired infrared and visible frames by sequence.

```text
dataset/
  sequence_01/
    ir/
      000001.png
      000002.png
    vi/
      000001.png
      000002.png
```

### 🖱️Test

Replace `path/to/your/dataset` with the path to your paired test sequences.

```bash
python test.py --test_root path/to/your/dataset
```

### 💻Experimental Results

#### Spatial Quality

![Qualitative fusion comparison across four datasets](fig/fusion.png)

#### Temporal Coherence

![Temporal slices sampled along the reference lines](fig/temporal1.png)

![Frame-wise difference maps for the temporal comparison](fig/temporal2.png)

#### Object Tracking

![Downstream object tracking comparison](fig/tracking.png)

### 🎓Citation

```bibtex
@inproceedings{wang2027evoman,
  title     = {EvoMAN: An Evolution-Driven Memory-Augmented Network for Infrared and Visible Video Fusion},
  author    = {Wang, Enlong and Li, Jiawei and Hua, Yunpeng and Yu, Hongwei and Zhang, Yudong and Ding, Yuchen and Zhang, Xiaowen and Wang, Wei and Chen, Jiansheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

### 🧩Acknowledgements

We thank the authors of [HDO](https://github.com/xiehousheng/HDO), [M3SVD](https://github.com/Linfeng-Tang/M3SVD), [NOT-156](https://rsidea.whu.edu.cn/NOT156_dataset.htm), and [VTMOT](https://github.com/wqw123wqw/PFTrack) for making their datasets available, [V2E](https://github.com/SensorsINI/v2e) for their event generation implementation.

### ♓Contact

Contact **Enlong Wang** at **[feifeiyu935@163.com](mailto:feifeiyu935@163.com)**, or [open an issue](https://github.com/Enlong-wang/EvoMAN/issues) for questions about the project.
