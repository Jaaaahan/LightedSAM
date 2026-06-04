# Lighted-SAM: Lightening Open-World SAM for Low-Light Segmentation

Lighted-SAM is a low-light segmentation model built on Segment Anything for open-world low-light segmentation. 

## Installation

Create a Python environment with Python 3.8 or newer, then install PyTorch and dependencies.

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu118
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install -r requirements.txt
```

If you prefer installing Segment Anything from a local checkout:

```bash
git clone https://github.com/facebookresearch/segment-anything.git
cd segment-anything
pip install -e .
```

## Repository Layout

```text
.
|-- train/
|   |-- train.py
|   |-- segment_anything_training/
|   `-- utils/
|-- eval/
|   |-- evaluate.py
|   |-- evalcoco.py
|   |-- eval.sh
|   |-- eval_lis_new.sh
|   |-- segment_anything/
|   |-- segment_anything_training/
|   `-- utils/
|-- requirements.txt
`-- README.md
```

## Dataset

The dataset link will be released later. The expected dataset root is `Dark_seg58k` with the following structure:

```text
Dark_seg58k/
|-- DID/
|-- LoL/
|-- LoLI_street/
|-- RELLISUR/
|-- SDSD/
```

Update the dataset paths in `train/train.py` before training. 

## Checkpoints

Lighted-SAM checkpoints will be released later.

For SAM backbone checkpoints, refer to [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything). 

## Training

Example command:

```bash
cd train
torchrun --nproc_per_node=8 train.py \
  --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
  --model-type vit_b \
  --output work_dirs/lighted_sam_b
```

Resume training from a Lighted decoder checkpoint:

```bash
cd train
torchrun --nproc_per_node=8 train.py \
  --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
  --restore_model /path/to/lighted_checkpoint/epoch_xx.pth \
  --start_epoch 20 \
  --max_epoch_num 30 \
  --model-type vit_b \
  --output work_dirs/lighted_sam_b
```


## Evaluation

Example command:

```bash
cd eval
python evaluate.py \
  --image_path /path/to/eval/images \
  --mask_path /path/to/eval/masks \
  --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
  --lighted_checkpoint /path/to/lighted_checkpoint/epoch_xx.pth \
  --model_type vit_b \
  --device cuda \
  --output_dir ./evaluation_results \
  --visualize False
```

## Notes

- Thanks to the excellent open-source projects [SAM](https://github.com/facebookresearch/segment-anything) and [HQ-SAM](https://github.com/SysCV/sam-hq).
