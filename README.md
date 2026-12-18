<div align="center">

<h1>Elucidating Representation Degradation Problem in Diffusion Model Training</h1>

<p>
  <b>Zhipeng Yao</b><sup>1*</sup>,
  <b>Dazhou Li</b><sup>3*</sup>,
  <b>Fan Zhu</b><sup>1</sup>,
  <b>Zitong Zhang</b><sup>1</sup>,
  <b>Wenbin Zhang</b><sup>4</sup>,
  <b>Xinwei He</b><sup>5</sup>,
  <b>Yeying Jin</b><sup>2&dagger;</sup>,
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
  <a href="https://arxiv.org/abs/2605.10790"><img src="https://img.shields.io/badge/arXiv-2605.10790-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/ZPyAo0591/Representation-Preservation-Diffusion-Models"><img src="https://img.shields.io/badge/GitHub-RPDM-181717.svg?logo=github" alt="GitHub"></a>
  <a href="https://openreview.net/forum?id=pMqHnGtnUU"><img src="https://img.shields.io/badge/NeurIPS%202026-5%2C%205%2C%205%20%2F%206%20(Accept)-7B2CBF.svg" alt="NeurIPS 2026" title="5: Accept"></a>
  <a href="https://openreview.net/forum?id=5SIOkKsRDd"><img src="https://img.shields.io/badge/ICLR%202027-3%2C%203%2C%203%20%2F%204%20(Weak%20Accept)-007ACC.svg" alt="ICLR 2027" title="3: Weak Accept"></a>
</p>

<br>

<p>
  <img src="./pics/prediction_distribution.png" width="90%" alt="Representation Degradation in Diffusion Models">
</p>

<p>
  <em>
    <b>Representation Degradation in Diffusion Models.</b>
    As forward diffusion progressively corrupts the inputs, the trained model's predicted image distribution becomes increasingly stretched and flattened, while the predicted noise distribution shifts from isotropic to anisotropic.
  </em>
</p>

</div>

<h2>📌 Abstract</h2>

<p>
Diffusion models have achieved remarkable success, yet training remains inefficient due to a severe optimization bottleneck, which we term Representation Degradation. As noise levels increase, the trained model's outputs exhibit progressive structural distortion, which can destabilize training and degrade generation quality. Our analysis shows that irreducible residuals induce gradient interference across noise levels through shared parameters, perturbing learned representations, while weak Neural Tangent Kernel (NTK) modes slow error correction. Based on a criterion for minimizing stationary parameter variance, we propose Representation Preservation Diffusion Models (RPDM), which reallocate optimization across noise levels without external representation guidance. Across diffusion backbones, RPDM improves representation and generation quality, accelerating training convergence.
</p>

<h2>🔬 Understanding Representation Degradation</h2>

<p>
We investigate representation degradation through the lens of the Neural Tangent Kernel (NTK), revealing how increasing noise levels weaken mode-wise error correction during diffusion model training.
</p>

<div align="center">

<p>
  <img src="./pics/ntk_analysis.png" width="95%" alt="NTK Analysis Across Diffusion Noise Levels">
</p>

<p>
  <b>NTK Analysis Across Diffusion Noise Levels.</b><br>
  The NTK block structure becomes less distinct at high noise levels, while several eigenvalues decrease, indicating weaker mode-wise error correction under local frozen-kernel dynamics.
</p>

</div>

<h2>📊 Main Results</h2>

<p>
RPDM improves learned representations and generation quality while accelerating training convergence across diffusion backbones, without external representation guidance.
</p>

<h3>Representation Quality</h3>

<div align="center">

<p>
  <img src="./pics/representation_quality.png" width="95%" alt="Representation Quality Evaluation">
</p>

<p>
  <em>Evaluation of learned representations through linear probing accuracy across diffusion timesteps and layer-wise effective rank across noise levels.</em>
</p>

</div>

<h3>Training Convergence</h3>

<p>
RPDM consistently accelerates training convergence across six DiT and U-ViT backbones on ImageNet 256×256.
</p>

<div align="center">

<p>
  <img src="./pics/convergence_curve.png" width="95%" alt="Training Convergence Comparison on ImageNet">
</p>

<p>
  <em>Convergence curves on ImageNet 256×256. Intermediate FID values of DiT are approximated from previously published training curves for visualization only.</em>
</p>

</div>

<h3>Generated Samples</h3>

<div align="center">

<p>
  <img src="./pics/samples.png" width="95%" alt="Generated ImageNet Samples">
</p>

<p>
  <em>Selected samples generated on ImageNet 256×256 with classifier-free guidance (w = 4.0).</em>
</p>

</div>

<h2>🚀 Quick Start</h2>

<p>Clone the repository and set up the environment:</p>

```bash
git clone https://github.com/ZPyAo0591/Representation-Preservation-Diffusion-Models.git
cd Representation-Preservation-Diffusion-Models

conda env create -f environment.yml
conda activate diffusion
```

<p>
Prepare the datasets following the Data Preparation instructions below.
Training commands and experimental configurations are provided in <a href="./run.sh">run.sh</a>.
</p>

<h2>🛠️ Requirements and Installation</h2>

<p>You can refer to the following instructions to configure the environment required for the experiments.</p>

<p>Create a new conda environment:</p>

```bash
conda env create -f environment.yml
conda activate diffusion
```

<p>Or install the necessary packages via pip:</p>

```bash
pip install -r requirements.txt
```

<h2>🗂️ Data Preparation</h2>

<h3>CelebA Dataset</h3>

<p>
We follow <a href="https://github.com/yang-song/score_sde/blob/0acb9e0ea3b8cccd935068cd9c657318fbc6ce4c/datasets.py#L121">ScoreSDE</a> and <a href="https://github.com/ermongroup/fairgen/blob/c5159789eb26699de26a4c306e6862ae3eb3cf39/src/preprocess_celeba.py#L41">FairGen</a> for data processing.
</p>

<ol>
  <li>
    <b>Download CelebA</b>: Download the dataset <a href="http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html">here</a> into the <code>data/</code> directory. Select <code>Align&amp;Cropped Images</code> and download <code>Img/img_align_celeba.zip</code>, <code>Anno/list_attr_celeba.txt</code>, and <code>Eval/list_eval_partition.txt</code>. Unzip <code>Img/img_align_celeba.zip</code> into <code>data/</code>.
  </li>
  <li>
    <b>Preprocess CelebA</b>: Run the following script for <code>--partition=[train, val, test]</code> to cache all necessary data. The preprocessed files will be saved in <code>CelebA/</code>.
  </li>
</ol>

```bash
python ./preprocessing/preprocess_celeba.py --data_dir=/path/to/data/ --out_dir=./CelebA --partition=train
```

<h3>ImageNet Dataset</h3>

<p>
For ImageNet, download the dataset from the <a href="https://image-net.org/download-images">official website</a>. We provide both online and offline preprocessing.
</p>

<h4>ImageNet-64</h4>

<ul>
  <li><b>Online Processing</b>: Integrated into <a href="/datasets/data_loader.py">data_loader.py</a>.</li>
  <li><b>Offline Preprocessing</b>: Use <a href="/preprocessing/image_resizer_imagenet.py">image_resizer_imagenet.py</a>:</li>
</ul>

```bash
python ./preprocessing/image_resizer_imagenet.py -i /path/to/imagenet -o /path/to/output --size 64 -r
```

<p>
We refer to <a href="https://arxiv.org/abs/1707.08819">this paper</a> and use code from <a href="https://github.com/PatrykChrabaszcz/Imagenet32_Scripts/blob/master/image_resizer_imagent.py">PatrykChrabaszcz/resize</a> and <a href="https://github.com/openai/guided-diffusion/blob/22e0df8183507e13a7813f8d38d51b072ca1e67c/guided_diffusion/image_datasets.py#L126">openai/guided-diffusion</a>, using BOX and BICUBIC methods for resizing.
</p>

<h4>ImageNet-256</h4>

<p>
For ImageNet-256, we crop images to 256x256 and compress them using AutoencoderKL from <a href="https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoder_kl.py">Diffusers</a>. We provide a preprocessing script at <a href="./preprocessing/encode.py">encode.py</a>:
</p>

```bash
python ./preprocessing/encode_latent.py --input /path/to/imagenet --output /path/to/output --batch_size 32 --image_size 256 --vae 'ema'
```

<p>
During compression, we use a scale factor of <code>0.18215</code> to stabilize diffusion model training, and divide by <code>0.18215</code> during decompression, following <a href="https://github.com/CompVis/latent-diffusion">LDM</a> and <a href="https://github.com/huggingface/diffusers/issues/437#issuecomment-1356945792">DiT</a>. The compressed latent codes are treated as images, except for their file extension.
</p>

<h2>📑 Reference Statistics</h2>

<p>
To compare different generative models, we use FID, sFID, Precision, Recall, and Inception Score, calculated using sample batches stored in <code>.npz</code> files.
</p>

<h3>Download Batches</h3>

<p>
OpenAI provides pre-computed sample batches for reference datasets and several baselines in <code>.npz</code> format. For download links, refer to <a href="./evaluations/README.md">evaluations/README.md</a>.
</p>

<h3>Compute Your Own Statistics</h3>

<p>
We also provide <a href="./preprocessing/cal_ref_stats.py">cal_ref_stats.py</a> to compute <code>sigma</code> and <code>mu</code> for custom datasets:
</p>

```bash
python ./preprocessing/cal_ref_stats.py --base_path=/path/to/dataset --dataset_type=train --dataset_name=my_dataset --batch_size=32 --image_size=64
```

<p>Additionally, we provide pre-calculated <code>.npz</code> files for CIFAR-10 and CelebA containing <code>mu</code> and <code>sigma</code> values.</p>

<h2>🚀 Train Model</h2>

<p>
To train our diffusion models and reproduce the results in our paper, use the command script at <a href="./run.sh">run.sh</a>, which includes experiment commands with the corresponding parameters.
</p>

<h2>💡 Acknowledgements</h2>

<p>
This repository is based on <a href="https://github.com/openai/guided-diffusion">openai/guided-diffusion</a>. We use implementations for sampling and FID evaluation from <a href="https://github.com/NVlabs/edm">NVlabs/edm</a>.
</p>

<h2>📚 Citation</h2>

<p>If you find this repository useful, please consider giving it a star ⭐ and citing our work 📄.</p>

```bibtex
@article{yao2026elucidating,
  title={Elucidating Representation Degradation Problem in Diffusion Model Training},
  author={Yao, Zhipeng and Li, Dazhou and Zhu, Fan and Zhang, Zitong and Zhang, Wenbin and He, Xinwei and Jin, Yeying and Yu, Rui},
  journal={arXiv preprint arXiv:2605.10790},
  year={2026}
}
```
