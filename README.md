<div align="center">

<h1>Elucidating Representation Degradation Problem in Diffusion Model Training</h1>

<p>
  <b>Zhipeng Yao</b><sup>1*</sup> &bull;
  <b>Dazhou Li</b><sup>3*</sup> &bull;
  <b>Fan Zhu</b><sup>1</sup> &bull;
  <b>Zitong Zhang</b><sup>1</sup> &bull;
  <b>Wenbin Zhang</b><sup>4</sup> &bull;
  <b>Xinwei He</b><sup>5</sup> &bull;
  <b>Yeying Jin</b><sup>2&dagger;</sup> &bull;
  <b>Rui Yu</b><sup>1&dagger;</sup>
</p>

<p>
  <sup>1</sup>University of Louisville &nbsp;&nbsp;
  <sup>2</sup>National University of Singapore &nbsp;&nbsp;
  <sup>3</sup>Shenyang University of Chemical Technology<br>
  <sup>4</sup>Florida International University &nbsp;&nbsp;
  <sup>5</sup>Huazhong Agricultural University
</p>

<p>
  <sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding authors
</p>

<p>
  <a href="https://arxiv.org/abs/2605.10790">
    <img src="https://img.shields.io/badge/arXiv-2605.10790-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://github.com/ZPyAo0591/Representation-Preservation-Diffusion-Models">
    <img src="https://img.shields.io/badge/GitHub-RPDM-181717.svg?logo=github" alt="GitHub">
  </a>
</p>

</div>

## 📌 Abstract

Diffusion models have achieved remarkable success, yet their training remains inefficient due to a severe optimization bottleneck, which we term **Representation Degradation**. As noise levels increase, the outputs of the trained model exhibit progressive structural distortion, which can destabilize training and impair generation quality. Our analysis shows that irreducible residuals induce gradient interference across noise levels through shared parameters, perturbing learned representations, while weak Neural Tangent Kernel (NTK) modes slow error correction. Based on a criterion for minimizing stationary parameter variance, we propose **Representation Preservation Diffusion Models (RPDM)**, which reallocate optimization across noise levels without external representation guidance. Across diffusion backbones, RPDM improves representation and generation quality, accelerating training convergence.

## 🔧 Method

For a generalized prediction target $y_\lambda = c_{x,\lambda} x_0 + c_{\epsilon,\lambda} \epsilon$ under log-SNR $\lambda$, RPDM reallocates optimization across noise levels via lightweight scalar loss weighting derived from the second moments of the scaled data and noise components:

$$M_1(\lambda) \propto \rho(\lambda) |\dot{\lambda}_{t(\lambda)}| \sqrt{c_{x,\lambda}^2 \alpha_\lambda^2 q_x + c_{\epsilon,\lambda}^2 \sigma_\lambda^2}$$

where $q_x = d^{-1}\mathbb{E}\|x_0\|_2^2$ ($q_x = 1$ in latent diffusion after latent normalization). RPDM requires no external pretrained encoders or architectural modifications and introduces negligible overhead ($\approx 0.8\text{–}1.0\text{ GFLOPs}$ total over 400K steps).

## 🏆 Main Results

### Part A: ImageNet 256&times;256 without CFG (400K Iterations)

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Backbone</th>
      <th align="left">Model</th>
      <th align="center">#Params</th>
      <th align="center">Iter.</th>
      <th align="center">FID&darr;</th>
      <th align="center">sFID&darr;</th>
      <th align="center">IS&uarr;</th>
      <th align="center">Prec.&uarr;</th>
      <th align="center">Rec.&uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">DiT-B/2</td>
      <td>DiT-B/2</td>
      <td align="center">130M</td>
      <td align="center">400K</td>
      <td align="center">43.4</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>SiT-B/2</td>
      <td align="center">130M</td>
      <td align="center">400K</td>
      <td align="center">33.0</td>
      <td align="center">6.5</td>
      <td align="center">43.7</td>
      <td align="center">0.53</td>
      <td align="center">0.63</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">130M</td>
      <td align="center">400K</td>
      <td align="center"><b>32.3</b></td>
      <td align="center">7.0</td>
      <td align="center"><b>46.6</b></td>
      <td align="center"><b>0.53</b></td>
      <td align="center"><b>0.66</b></td>
    </tr>
    <tr>
      <td rowspan="3">DiT-L/2</td>
      <td>DiT-L/2</td>
      <td align="center">458M</td>
      <td align="center">400K</td>
      <td align="center">23.3</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>SiT-L/2</td>
      <td align="center">458M</td>
      <td align="center">400K</td>
      <td align="center">18.8</td>
      <td align="center">5.3</td>
      <td align="center">72.0</td>
      <td align="center">0.64</td>
      <td align="center">0.64</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">458M</td>
      <td align="center">400K</td>
      <td align="center"><b>17.2</b></td>
      <td align="center">6.5</td>
      <td align="center"><b>78.9</b></td>
      <td align="center">0.62</td>
      <td align="center"><b>0.67</b></td>
    </tr>
    <tr>
      <td rowspan="3">DiT-XL/2</td>
      <td>DiT-XL/2</td>
      <td align="center">675M</td>
      <td align="center">400K</td>
      <td align="center">19.5</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>SiT-XL/2</td>
      <td align="center">675M</td>
      <td align="center">400K</td>
      <td align="center">17.2</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">675M</td>
      <td align="center">400K</td>
      <td align="center"><b>15.0</b></td>
      <td align="center">6.4</td>
      <td align="center"><b>86.4</b></td>
      <td align="center"><b>0.64</b></td>
      <td align="center"><b>0.66</b></td>
    </tr>
    <tr>
      <td rowspan="2">U-ViT-M/2</td>
      <td>U-ViT-M/2</td>
      <td align="center">131M</td>
      <td align="center">400K</td>
      <td align="center">27.7</td>
      <td align="center">7.0</td>
      <td align="center">50.9</td>
      <td align="center">0.55</td>
      <td align="center">0.66</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">131M</td>
      <td align="center">400K</td>
      <td align="center"><b>19.9</b></td>
      <td align="center"><b>7.0</b></td>
      <td align="center"><b>70.8</b></td>
      <td align="center"><b>0.60</b></td>
      <td align="center"><b>0.66</b></td>
    </tr>
    <tr>
      <td rowspan="2">U-ViT-L/2</td>
      <td>U-ViT-L/2</td>
      <td align="center">287M</td>
      <td align="center">400K</td>
      <td align="center">20.4</td>
      <td align="center">6.6</td>
      <td align="center">68.0</td>
      <td align="center">0.60</td>
      <td align="center">0.67</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">287M</td>
      <td align="center">400K</td>
      <td align="center"><b>15.0</b></td>
      <td align="center">6.7</td>
      <td align="center"><b>86.3</b></td>
      <td align="center"><b>0.64</b></td>
      <td align="center">0.65</td>
    </tr>
    <tr>
      <td rowspan="3">U-ViT-H/2</td>
      <td>U-ViT-H/2</td>
      <td align="center">501M</td>
      <td align="center">400K</td>
      <td align="center">13.7</td>
      <td align="center">5.6</td>
      <td align="center">87.9</td>
      <td align="center">0.65</td>
      <td align="center">0.65</td>
    </tr>
    <tr>
      <td>+ Min-SNR</td>
      <td align="center">501M</td>
      <td align="center">400K</td>
      <td align="center">11.7</td>
      <td align="center">6.6</td>
      <td align="center">99.7</td>
      <td align="center">0.66</td>
      <td align="center">0.65</td>
    </tr>
    <tr>
      <td><b>+ RPDM (ours)</b></td>
      <td align="center">501M</td>
      <td align="center">400K</td>
      <td align="center"><b>8.9</b></td>
      <td align="center"><b>5.4</b></td>
      <td align="center"><b>114.3</b></td>
      <td align="center"><b>0.68</b></td>
      <td align="center"><b>0.66</b></td>
    </tr>
  </tbody>
</table>
</div>

### Part B: System-Level Comparison on ImageNet 256&times;256 with CFG

Results marked with `*` apply classifier-free guidance scheduling (guidance interval).

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">Epochs</th>
      <th align="center">FID&darr;</th>
      <th align="center">sFID&darr;</th>
      <th align="center">IS&uarr;</th>
      <th align="center">Prec.&uarr;</th>
      <th align="center">Rec.&uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7"><i>Pixel Diffusion</i></td></tr>
    <tr>
      <td>ADM-U</td>
      <td align="center">400</td>
      <td align="center">3.94</td>
      <td align="center">6.14</td>
      <td align="center">186.7</td>
      <td align="center">0.82</td>
      <td align="center">0.52</td>
    </tr>
    <tr>
      <td>VDM++</td>
      <td align="center">560</td>
      <td align="center">2.40</td>
      <td align="center">-</td>
      <td align="center">225.3</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>Simple Diffusion</td>
      <td align="center">800</td>
      <td align="center">2.77</td>
      <td align="center">-</td>
      <td align="center">211.8</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr><td colspan="7"><i>Latent Diffusion, U-Net &amp; Transformer</i></td></tr>
    <tr>
      <td>LDM-4</td>
      <td align="center">200</td>
      <td align="center">3.60</td>
      <td align="center">-</td>
      <td align="center">247.7</td>
      <td align="center">0.87</td>
      <td align="center">0.48</td>
    </tr>
    <tr>
      <td>MaskDiT</td>
      <td align="center">1600</td>
      <td align="center">2.28</td>
      <td align="center">5.67</td>
      <td align="center">276.6</td>
      <td align="center">0.80</td>
      <td align="center">0.61</td>
    </tr>
    <tr>
      <td>SD-DiT</td>
      <td align="center">480</td>
      <td align="center">3.23</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>Min-SNR*</td>
      <td align="center">1400</td>
      <td align="center">1.57</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>DiT-XL/2</td>
      <td align="center">1400</td>
      <td align="center">2.27</td>
      <td align="center">4.60</td>
      <td align="center">278.2</td>
      <td align="center"><b>0.83</b></td>
      <td align="center">0.57</td>
    </tr>
    <tr>
      <td>SiT-XL/2</td>
      <td align="center">1400</td>
      <td align="center">2.06</td>
      <td align="center">4.50</td>
      <td align="center">270.3</td>
      <td align="center">0.82</td>
      <td align="center">0.59</td>
    </tr>
    <tr>
      <td>REPA*</td>
      <td align="center">800</td>
      <td align="center"><b>1.42</b></td>
      <td align="center">4.70</td>
      <td align="center">305.7</td>
      <td align="center">0.80</td>
      <td align="center"><b>0.65</b></td>
    </tr>
    <tr><td colspan="7"><i>Latent Diffusion, Transformer + U-Net Hybrid</i></td></tr>
    <tr>
      <td>DiffiT*</td>
      <td align="center">-</td>
      <td align="center">1.73</td>
      <td align="center">-</td>
      <td align="center">276.5</td>
      <td align="center">0.80</td>
      <td align="center">0.62</td>
    </tr>
    <tr>
      <td>MDTv2-XL/2*</td>
      <td align="center">1080</td>
      <td align="center">1.58</td>
      <td align="center">4.52</td>
      <td align="center">314.7</td>
      <td align="center">0.79</td>
      <td align="center">0.65</td>
    </tr>
    <tr>
      <td>U-ViT-H/2</td>
      <td align="center">400</td>
      <td align="center">2.29</td>
      <td align="center">5.68</td>
      <td align="center">263.9</td>
      <td align="center">0.82</td>
      <td align="center">0.57</td>
    </tr>
    <tr>
      <td><b>U-ViT-H/2 + RPDM (ours)</b></td>
      <td align="center">800</td>
      <td align="center">1.89</td>
      <td align="center"><b>4.48</b></td>
      <td align="center">282.5</td>
      <td align="center">0.82</td>
      <td align="center">0.60</td>
    </tr>
    <tr>
      <td><b>U-ViT-H/2 + RPDM (ours)*</b></td>
      <td align="center">800</td>
      <td align="center"><b>1.45</b></td>
      <td align="center">4.51</td>
      <td align="center"><b>315.4</b></td>
      <td align="center">0.81</td>
      <td align="center">0.62</td>
    </tr>
  </tbody>
</table>
</div>

### Part C: Complementarity with REPA (DiT-B/2, w/o CFG)

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">100K</th>
      <th align="center">200K</th>
      <th align="center">300K</th>
      <th align="center">400K</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Baseline</td>
      <td align="center">75.80</td>
      <td align="center">57.50</td>
      <td align="center">48.20</td>
      <td align="center">43.40</td>
    </tr>
    <tr>
      <td>RPDM (ours)</td>
      <td align="center">60.00</td>
      <td align="center">43.60</td>
      <td align="center">36.80</td>
      <td align="center">32.30</td>
    </tr>
    <tr>
      <td>REPA</td>
      <td align="center">55.65</td>
      <td align="center">42.68</td>
      <td align="center">37.08</td>
      <td align="center">34.47</td>
    </tr>
    <tr>
      <td><b>RPDM + REPA</b></td>
      <td align="center"><b>52.58</b></td>
      <td align="center"><b>36.62</b></td>
      <td align="center"><b>31.20</b></td>
      <td align="center"><b>28.87</b></td>
    </tr>
  </tbody>
</table>
</div>

### Part D: CelebA 64&times;64 (Unconditional)

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Architecture</th>
      <th align="left">Method</th>
      <th align="center">#Params</th>
      <th align="center">FID&darr;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">U-Net</td>
      <td>DDIM</td>
      <td align="center">79M</td>
      <td align="center">3.26</td>
    </tr>
    <tr>
      <td>Soft Truncation</td>
      <td align="center">62M</td>
      <td align="center">1.90</td>
    </tr>
    <tr>
      <td><b>U-Net (RPDM)</b></td>
      <td align="center">59M</td>
      <td align="center"><b>1.53</b></td>
    </tr>
    <tr>
      <td rowspan="3">Transformer</td>
      <td>U-ViT-S</td>
      <td align="center">44M</td>
      <td align="center">2.87</td>
    </tr>
    <tr>
      <td>DiT-S</td>
      <td align="center">33M</td>
      <td align="center">3.00</td>
    </tr>
    <tr>
      <td><b>DiT-S (RPDM)</b></td>
      <td align="center">33M</td>
      <td align="center"><b>2.37</b></td>
    </tr>
  </tbody>
</table>
</div>

## 🛠️ Requirements and Installation
You can refer to the following instructions to configure the environment required for the experiments.

You can create a new conda environment:

```bash
conda env create -f environment.yml
conda activate diffusion
```

or install the necessary package by:

```bash
pip install -r requirements.txt
```

## 🗂️ Data Preparation
#### CelebA Dataset
We follow [ScoreSDE](https://github.com/yang-song/score_sde/blob/0acb9e0ea3b8cccd935068cd9c657318fbc6ce4c/datasets.py#L121) and [FairGen](https://github.com/ermongroup/fairgen/blob/c5159789eb26699de26a4c306e6862ae3eb3cf39/src/preprocess_celeba.py#L41) for data processing.

1. **Download CelebA**: Download the dataset [here](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) into the `data/` directory. Select `Align&Cropped Images` and download `Img/img_align_celeba.zip`, `Anno/list_attr_celeba.txt`, and `Eval/list_eval_partition.txt`. Unzip `Img/img_align_celeba.zip` into `data/`.

2. **Preprocess CelebA**:
   ```bash
   python ./preprocessing/preprocess_celeba.py --data_dir=/path/to/data/ --out_dir=./CelebA --partition=train
   ```
   Run this script for `--partition=[train, val, test]` to cache all necessary data. The preprocessed files will be saved in `CelebA/`.

#### ImageNet Dataset
For ImageNet, download the dataset from the [official website](https://image-net.org/download-images). We provide both online and offline preprocessing:
##### ImageNet-64
- **Online Processing**: The functionality for online processing is integrated into [data_loader.py](/datasets/data_loader.py).
- **Offline Preprocessing for ImageNet-64**: Use the script at [image_resizer_imagenet.py](/preprocessing/image_resizer_imagenet.py).
```bash
python ./preprocessing/image_resizer_imagenet.py -i /path/to/imagenet -o /path/to/output --size 64 -r
```

We refer to the methods described in [this paper](https://arxiv.org/abs/1707.08819) and use code from [PatrykChrabaszcz/resize](https://github.com/PatrykChrabaszcz/Imagenet32_Scripts/blob/master/image_resizer_imagent.py) and [openai/guided diffusion](https://github.com/openai/guided-diffusion/blob/22e0df8183507e13a7813f8d38d51b072ca1e67c/guided_diffusion/image_datasets.py#L126). We use BOX and BICUBIC methods to ensure high-quality resizing.

##### ImageNet-256
For ImageNet-256, we crop images to 256x256 and compress them using AutoencoderKL from [Diffusers](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoder_kl.py). We provide a preprocessing script at [encode.py](./preprocessing/encode.py).
```bash
python ./preprocessing/encode_latent.py --input /path/to/imagenet --output /path/to/output --batch_size 32 --image_size 256 --vae 'ema'
```
During compression, we use a scale factor of 0.18215 to stabilize diffusion model training, and similarly, divide by 0.18215 during decompression. This follows practices from [LDM](https://github.com/CompVis/latent-diffusion) and [DiT](https://github.com/huggingface/diffusers/issues/437#issuecomment-1356945792).

The compressed latent codes are treated as images, except for their file extension.

## 📑 Reference Statistics
To compare different generative models, we use FID, sFID, Precision, Recall, and Inception Score. These metrics are calculated using batches of samples stored in `.npz` (numpy) files.

#### Download Batches
OpenAI provides pre-computed sample batches for reference datasets and several baselines, all stored in `.npz` format. For links to download all the sample and reference batches, refer to [evaluations/README.md](./evaluations/README.md).

#### Compute Your Own Statistics
We also provide a script at [cal_ref_stats.py](./preprocessing/cal_ref_stats.py) to calculate `sigma` and `mu` for custom datasets, which are used for FID and Inception Score calculations. You can use this script to compute reference statistics on your own dataset.
```bash
python ./preprocessing/cal_ref_stats.py --base_path=/path/to/dataset --dataset_type=train --dataset_name=my_dataset --batch_size=32 --image_size=64
```
Additionally, we provide pre-calculated `.npz` files for CIFAR-10 and CelebA, which include `mu` and `sigma` values.

## 🚀 Train Model
To train our diffusion models, we provide a command script located at [run.sh](./run.sh). You can use this script to reproduce our results. The script includes various experiment commands with the necessary parameters to quickly reproduce the results presented in our paper.

## 💡 Acknowledgements
This repository is based on [openai/guided-diffusion](https://github.com/openai/guided-diffusion). We use implementations for sampling and FID evaluation from [NVlabs/edm](https://github.com/NVlabs/edm).

## 📚 Citation

If you find this repository useful, please consider giving it a star ⭐ and citing our work 📄.

```bibtex
@article{yao2026elucidating,
  title={Elucidating Representation Degradation Problem in Diffusion Model Training},
  author={Yao, Zhipeng and Li, Dazhou and Zhu, Fan and Zhang, Zitong and Zhang, Wenbin and He, Xinwei and Jin, Yeying and Yu, Rui},
  journal={arXiv preprint arXiv:2605.10790},
  year={2026}
}
```
