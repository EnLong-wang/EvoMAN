# EvoMAN

**EvoMAN: An Evolution-Driven Memory-Augmented Network for Infrared and Visible Video Fusion**

AAAI 2027

Enlong Wang, Jiawei Li, Yunpeng Hua, Hongwei Yu, Yudong Zhang, Yuchen Ding, Xiaowen Zhang, Wei Wang, and Jiansheng Chen

<!-- Paper link -->

## Framework

EvoMAN extracts motion cues from infrared video and estimates event-based temporal cues from visible video. It combines these cues into a joint evolution prior that guides spatial fusion and retrieves relevant features from a bounded memory bank. The model uses both current frames and historical context to fuse the video stream.

![Comparison of short-window fusion and EvoMAN's long-term memory](fig/intro.png)

![EvoMAN architecture and memory pipeline](fig/pipeline.png)

## Requirements

- Python 3.10
- PyTorch 2.2.2
- Torchvision 0.17.2

Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Pretrained Models

Download the [EvoMAN pretrained weights](https://drive.google.com/file/d/1Nut6nALNsI9b3N31mpXO_3F9AOyhb42K/view?usp=sharing) and save the file as `weights/evoman.pt` in the repository. This is the default checkpoint path for inference.

## Dataset Setting

Organize paired infrared and visible frames by sequence. Corresponding frames must have matching filename stems and image dimensions.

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

## Test

Replace `path/to/your/dataset` with the path to your paired test sequences.

```bash
python test.py --test_root path/to/your/dataset
```

The default output directory is `results/fused_rgb/`. Use `--output_dir` to change it, `--checkpoint` to load another checkpoint, or `--save_y` to save fused luminance.

## Train

For training from scratch, add one prepared V2E pseudo-event array for each visible frame at `<sequence>/vi_e/<frame_stem>.npy`. Use the source frame dimensions with array layout `[H, W]`, `[C, H, W]`, or `[H, W, C]`.

```bash
python train.py --train_root path/to/your/training_dataset
```

Training saves checkpoints in `checkpoints/`. The default crop is 256 by 256 pixels. Set `--crop_size` for smaller frames.

To fine-tune the pretrained model on paired frames, skip event warm-up.

```bash
python train.py --train_root path/to/your/training_dataset --resume weights/evoman.pt --warmup_epochs 0
```

Both scripts compute infrared motion priors online by default. For prepared priors, store each single-channel array at `<sequence>/ir_m/<frame_stem>.npy` and pass `--use_cached_ir_prior`.

## Experimental Results

### Infrared and Visible Video Fusion

![Qualitative fusion comparison across four datasets](fig/fusion.png)

### Temporal Coherence

![Temporal slices sampled along the reference lines](fig/temporal1.png)

![Frame-wise difference maps for the temporal comparison](fig/temporal2.png)

### Object Tracking

![Downstream object tracking comparison](fig/tracking.png)

## Citation

```bibtex
@inproceedings{wang2027evoman,
  title     = {EvoMAN: An Evolution-Driven Memory-Augmented Network for Infrared and Visible Video Fusion},
  author    = {Wang, Enlong and Li, Jiawei and Hua, Yunpeng and Yu, Hongwei and Zhang, Yudong and Ding, Yuchen and Zhang, Xiaowen and Wang, Wei and Chen, Jiansheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [HDO](https://github.com/xiehousheng/HDO), [M3SVD](https://github.com/Linfeng-Tang/M3SVD), [NOT-156](https://rsidea.whu.edu.cn/NOT156_dataset.htm), and [VTMOT](https://github.com/wqw123wqw/PFTrack) for making their datasets available.

## Contact
