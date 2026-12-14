<h1 align="center">NumCAD</h1>
<p align="center"><b>Numbers Matter: Rethinking Numerical Reasoning for CAD Generation</b></p>
<p align="center">Zhenshan Tan, Kesen Zhao, Zhouli Yu, Xianyi Chen, Ran Chen, Qi Cui, Qi Guo, Tianrun Chen, Deyi Ji, Qi Zhu, Lanyun Zhu, Xingyu Zhu, Yi Tan, Cheng Chen</p>

<p align="center">
  <a href="https://tanxserious.github.io/NumCAD/assets/NumCAD-paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <a href="https://tanxserious.github.io/NumCAD/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?logo=googlechrome&logoColor=white" alt="Project page"></a>
</p>

## Video

https://github.com/user-attachments/assets/ebc1aabf-f6dc-4575-a1c6-991b66f6839c

## Abstract

Recent advances in multimodal large language models have enabled the generation of executable parametric CAD programs from images, combining modeling operations with numerical parameters. Yet, knowing which operations to perform is not enough to reconstruct the correct geometry; the numerical parameters determine what these operations actually construct. Unlike ordinary text, CAD numbers are continuous and spatially interdependent, jointly defining the final 3D shape. While existing methods largely focus on planning modeling operations, numerical parameters are still commonly predicted as text tokens, without fully capturing their underlying structure. To address this, we propose NumCAD, which models numerical structure both across parameters and within individual values. First, we propose a Numeric Structure-Aware Loss that incorporates numerical proximity and place-value information into token-level supervision through digit-wise interval distances. Second, we introduce a Numeric Blueprint that establishes the coarse spatial layout of each construction step in a canonical coordinate system, guiding precise parameter generation. Furthermore, we leverage the executability of CAD programs to develop geometry-feedback-guided self-distillation, which selects high-quality construction trajectories through geometric verification and distills them back into the model. Experimental results show that our method outperforms existing approaches conditioned on both multi-view images and point clouds, despite using only a single image as input.

## Method

![NumCAD method overview](assets/method.png)

This repository provides the supervised Numeric Blueprint and Numeric Structure-Aware Loss code.

## Training and testing

Use Linux, Python 3.10 or newer, CUDA, and a local Qwen3-VL checkpoint. Install the package and CadQuery dependency:

```bash
pip install -e ".[blueprint]"
```

Place the training JSON and images as described below. Set `MODEL`, `DATA`, `IMG`, `OUT`, and the required training variables listed in `train_merged.sh` in your shell. The bundled DeepSpeed configuration is at `configs/deepspeed_zero2.json`.

```bash
export MODEL=./models/base
export DATA=./data/merged_train.json
export IMG=./data/merged_root
export OUT=./outputs/run
bash train_merged.sh
```

Run inference with a trained checkpoint:

```bash
python hf_generate_cad.py \
  --model ./outputs/run \
  --processor ./models/base \
  --question-file ./data/questions.jsonl \
  --image-folder ./data/test_images \
  --answers-file ./outputs/predictions.jsonl
```

## Data layout

Put the training JSON at `data/merged_train.json` and its images under `data/merged_root/`. Each training record links an image to the CADQuery program used as its supervision target. The blueprint preparation scripts insert plan v3 coarse-box comments into the norm15 program text; the model learns to generate that complete text from the image. The JSON reader accepts the source data format documented in `src/qwen3vl_cad/data.py`.

For inference, put JSONL requests under `data/questions.jsonl` and the referenced images under `data/test_images/`. The inference reader expects `question_id`, `image`, and `text` fields.

The preparation scripts are in `blueprint/`. `blueprint/build_merged.py` combines prepared source JSON files and image roots into the merged training layout.
