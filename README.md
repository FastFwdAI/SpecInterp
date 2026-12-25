<div align="center">

<img src="assets/hero.webp" width="100%" alt="SpecInterp: From Model Points to Capability Surfaces. Efficient training-free interpolation via speculative decoding.">

<p><a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5eead4?style=for-the-badge&labelColor=0d1238" alt="License: MIT"></a> <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-a78bfa?style=for-the-badge&labelColor=0d1238&logo=python&logoColor=white" alt="Python: 3.10+"></a> <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.5%20%7C%202.7-ffc861?style=for-the-badge&labelColor=0d1238&logo=pytorch&logoColor=white" alt="PyTorch: 2.5 | 2.7"></a> <a href="#method"><img src="https://img.shields.io/badge/Models-frozen-c4b5fd?style=for-the-badge&labelColor=0d1238" alt="Models: frozen"></a></p>

<b><a href="#overview">Overview</a> · <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#installation">Installation</a> · <a href="#quick-start">Quick start</a> · <a href="#reproducing-the-paper">Reproduce</a> · <a href="#citation">Citation</a></b>

<sub>Official PyTorch implementation</sub>

</div>

<br>

<img src="assets/stats.png" width="100%" alt="12.51% larger coverage on LlamaGen and 7.81% on FlexAR over the best baseline; 329 to 500 tokens per second on LlamaGen B to L as s goes from 0 to 8; no training.">

**TL;DR.** SpecInterp turns a draft–target pair of frozen models into a continuum of speed–quality operating points: a single knob $s$ relaxes fidelity to the large model in exchange for higher draft acceptance, and speculative decoding turns that acceptance into speed. No training or parameter updates are needed.

## 🎛️ One knob, from the large model to the small one

<img src="assets/demo.webp" width="100%" alt="Animation: as the strength s grows from 1 to 8, the node law moves from the target to the draft, the generated chair changes, and FlexAR 113M to 3B speeds up from 167 to 254 tokens per second.">

<p align="center"><em>Turning up s moves the sampled law from the target toward the draft. Images and measurements: FlexAR 113M → 3B.</em></p>

<p align="center">
  <img src="assets/teaser.png" width="95%" alt="SpecInterp teaser">
</p>
<p align="center"><em>Two frozen models, more inference-time choices: SpecInterp interpolates between a small and a large frozen model at inference time.</em></p>

<a id="overview"></a>

## 🔭 Overview

Model families usually ship a small number of discrete pretrained sizes, while users want flexible trade-offs between inference speed and output quality, and training extra models to fill the gaps is costly. We call the set of speed–quality combinations attainable from a family's frozen models its **capability surface**, and aim to expand it without training. Speculative decoding verifies draft proposals in parallel while preserving the larger model's distribution; moving the sampling distribution toward the smaller model increases acceptance, amortizing verification over more output tokens. SpecInterp is a training-free distribution-interpolation method that selects this distribution through a KL–TV objective balancing target fidelity against draft acceptance.

<a id="highlights"></a>

## ✨ Highlights

- **Training-free.** All checkpoints stay frozen; SpecInterp only changes how drafted tokens are verified.
- **One knob.** A single strength $s \ge 0$ trades target fidelity for draft acceptance. At $s = 0$ it is lossless speculative decoding (SpecInfer); larger $s$ moves the output toward the draft model.
- **Principled node law.** The KL–TV objective has a unique minimizer in clipped-ratio form, and the local KL to the target is at most $s^2/8$ nats.
- **Two model families.** Class-conditional LlamaGen (B, L, XL, XXL, 3B) on ImageNet and text-to-image FlexAR (113M, 382M, 1B, 3B) on GenEval.
- **Larger capability surface.** 12.51% larger speed–quality coverage area on LlamaGen and 7.81% on FlexAR than each task's strongest baseline.

<a id="method"></a>

## 🧠 Method

<div align="center">
  <img src="assets/method.png" width="85%" alt="SpecInterp method overview"><br>
  <em>(a) A frozen family supplies draft–target pairs. (b) The KL–TV objective builds a clipped node law M<sub>s</sub> from draft q and target p. (c) Sweeping pairs and strengths builds the family's speed–quality capability surface. (d) The draft proposes a tree, the target scores all nodes in one pass, and recursive rejection sampling realizes M<sub>s</sub>.</em>
</div>

<br>

At every node of the speculative token tree, with target law $p$ and draft law $q$, SpecInterp replaces $p$ by

```math
M_s=\arg\min_{M\ll p}\ \mathrm{KL}(M\Vert p)+s\,\mathrm{TV}(M,q),
```

whose unique solution is the clipped law

```math
M_s(y)=p(y)\,\mathrm{clip}\!\left(\frac{q(y)}{p(y)},\,A,\,A e^{s}\right),\qquad \sum_y M_s(y)=1,\quad A\in[e^{-s},1].
```

Inside the clipping band $M_s$ copies the draft, so a first candidate there is always accepted; outside it, $M_s$ is capped at $Ae^{s}p$ or floored at $Ap$. The strength $s$ is the width of the band on the log scale, so $\log(M_s/p)$ spans at most $s$. The drafted candidates are verified against $M_s$ with SpecInfer-style recursive rejection sampling on the tree $(2, 2, 1, 1)$, which emits exactly $M_s$ at each reached internal node; $s = 0$ recovers the target's autoregressive law.

<a id="results"></a>

## 📈 Results

<p align="center">
  <img src="assets/tradeoffs.png" width="95%" alt="Speed-quality trade-offs">
</p>
<p align="center"><em>Speed–quality trade-offs at CFG 1.5: (a) LlamaGen B→L on ImageNet recall; (b) FlexAR 113M→3B on GenEval. Dashed lines mark standalone autoregressive quality.</em></p>

Speed–quality coverage area (%; higher is better). $S_0$ holds the two standalone AR endpoints, $\Delta A$ is the area added beyond them (percentage points).

| Method | LlamaGen B→L $A$ | $\Delta A$ | FlexAR 113M→3B $A$ | $\Delta A$ |
|:--|:--:|:--:|:--:|:--:|
| AR ($S_0$) | 20.68 | – | 2.48 | – |
| Lenience | 49.38 | 28.70 | 49.32 | 46.84 |
| Cactus | 50.73 | 30.05 | 36.41 | 33.93 |
| DIVERSED (static) | 28.29 | 7.61 | 19.38 | 16.90 |
| Speculative Cascades (Diff) | 29.01 | 8.33 | 32.11 | 29.63 |
| SpecInfer | 21.21 | 0.53 | 9.26 | 6.78 |
| **SpecInterp** | **57.07** | **36.40** | **53.17** | **50.69** |

<details>
<summary>Best quality under latency budgets (seconds/image, CFG 1.5)</summary>

<br>

| | LlamaGen B→L FID ↓ | | | FlexAR 113M→3B GenEval (%) ↑ | | |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| Budget (s) | 1.2361 | 1.4475 | 1.6588 | 1.4809 | 1.9795 | 2.4780 |
| SpecInfer | – | – | – | – | 42.12 | 42.12 |
| Lenience | 15.32 | 13.98 | 11.72 | 37.95 | 41.95 | 41.95 |
| Cactus | 16.83 | 16.83 | 15.56 | 37.73 | 39.65 | 39.65 |
| DIVERSED | – | 17.35 | 15.46 | 34.53 | 38.96 | 40.16 |
| Cascades | – | 14.73 | 12.62 | 37.95 | 40.46 | 40.46 |
| **SpecInterp** | **15.30** | **13.08** | **11.16** | **38.66** | **42.68** | **42.68** |

– : no configuration meets the budget.

</details>

<p align="center">
  <img src="assets/frontiers.png" width="95%" alt="Family capability-surface frontiers">
</p>
<p align="center"><em>Frontiers of the model-family capability surfaces for LlamaGen (left) and FlexAR (right). Colors identify model pairs, marker shapes the interpolation strength, and stars the standalone AR models. The LlamaGen FID axis is inverted.</em></p>

<a id="installation"></a>

## ⚙️ Installation

* LlamaGen: python 3.10+, torch 2.5.1 (CUDA 12.4), triton 3.1.0
* FlexAR: python 3.11, torch 2.7.1+cu126, triton 3.3.1, `flextok_ar` (search-over-tokens @ e7564c55),
  `l3m` (ml-l3m @ 2510ed45), `flextok`, hydra-core, omegaconf, safetensors, timm, transformers
* Evaluation: TensorFlow (ADM evaluator, FID / Recall); the official GenEval environment

```
pip install -r requirements.txt
```

<a id="checkpoints"></a>

## 📦 Checkpoints

<details open>
<summary>Required weights, code and evaluation assets</summary>

<br>

| asset | source | location |
|---|---|---|
| LlamaGen c2i B / L / XL / XXL / 3B (384) and `vq_ds16_c2i.pt` | huggingface.co/FoundationVision/LlamaGen | `checkpoints/llamagen/` |
| LlamaGen code | github.com/FoundationVision/LlamaGen | `third_party/LlamaGen/` |
| FlexAR 113M / 382M / 1B / 3B (`config.yaml`, `model.safetensors`) | Hugging Face `EPFL-VILAB/FlexAR-<size>-T2I` | `checkpoints/flexar/weights/flexar/<size>/` |
| flan-t5-xl | Hugging Face `google/flan-t5-xl` | `checkpoints/flexar/weights/text/flan-t5-xl/` |
| FlexTok decoder | Hugging Face `EPFL-VILAB/flextok_d18_d28_dfn` | `checkpoints/flextok_d18_d28_dfn/` |
| `VIRTUAL_imagenet256_labeled.npz`, `classify_image_graph_def.pb` | openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/ | any |
| GenEval code, prompts and detector | github.com/djghosh13/geneval | `third_party/geneval/`, `checkpoints/geneval_detector/` |

</details>

> [!NOTE]
> Set `generation.cfg_factor: 1.5` in the `config.yaml` of every FlexAR model.

<a id="quick-start"></a>

## 🚀 Quick start

Generate a few LlamaGen B→L samples with lossless SpecInfer and SpecInterp at $s = 1$:

```
python scripts/generate.py --family llamagen --drafter B --target L --methods specinfer,tilt-mcsd:1 --samples 8 --out runs/quickstart
```

Every script takes a comma-separated list of method strings:

| method string | method |
|---|---|
| `ar` | model alone |
| `specinfer` | SpecInfer |
| `tilt-mcsd:<s>` | SpecInterp with strength s |
| `lenient:<l>` | Lenience |
| `cactus:<delta>` | Cactus |
| `mix:<lam>` | static DIVERSED (Mixture) |
| `cascade:<theta>` | Speculative Cascades (Diff) |

Tree (2, 2, 1, 1). Grids: `configs/grids.json`.

<a id="reproducing-the-paper"></a>

## 🔬 Reproducing the paper

<details>
<summary><b>LlamaGen B → L</b> (Figure 3a, Tables 1–2)</summary>

<br>

```
M=specinfer,tilt-mcsd:0.25,tilt-mcsd:0.5,tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8
M=$M,lenient:0.69,lenient:0.58,lenient:0.41,lenient:0.2,lenient:0.1,lenient:0.047,lenient:0.01
M=$M,cactus:1.4e-05,cactus:4.3e-05,cactus:0.00018,cactus:0.0011,cactus:0.0043,cactus:0.014,cactus:1.3
M=$M,mix:0.125,mix:0.25,mix:0.375,mix:0.5,mix:0.625,mix:0.75,mix:0.875
M=$M,cascade:0,cascade:0.0013,cascade:0.0057,cascade:0.022,cascade:0.054,cascade:0.092,cascade:0.74
python scripts/generate.py --family llamagen --drafter B --target L --methods $M --out runs/lg_B_L
python scripts/generate.py --family llamagen --target L --methods ar --out runs/lg_ar_L
python scripts/generate.py --family llamagen --target B --methods ar --out runs/lg_ar_B
python scripts/generate.py --family llamagen --drafter B --target L --methods $M --out runs/lg_B_L --export
python scripts/eval_llamagen.py --make-reference --ref-batch VIRTUAL_imagenet256_labeled.npz --assets eval_assets \
    --evaluator third_party/LlamaGen/evaluations/c2i/evaluator.py --inception classify_image_graph_def.pb
python scripts/eval_llamagen.py --run runs/lg_B_L --methods $M --assets eval_assets \
    --evaluator third_party/LlamaGen/evaluations/c2i/evaluator.py --inception classify_image_graph_def.pb
```

5000 images (labels i mod 1000), generated at 384×384 and evaluated at 256×256.

</details>

<details>
<summary><b>FlexAR 113M → 3B</b> (Figure 3b, Tables 1–2)</summary>

<br>

```
M=specinfer,tilt-mcsd:0.25,tilt-mcsd:0.5,tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8
M=$M,lenient:0.68,lenient:0.56,lenient:0.38,lenient:0.18,lenient:0.08,lenient:0.033,lenient:0.01
M=$M,cactus:6.6e-06,cactus:2e-05,cactus:8.4e-05,cactus:0.00052,cactus:0.0021,cactus:0.0068,cactus:0.63
M=$M,mix:0.2,mix:0.29,mix:0.43,mix:0.64,mix:0.77,mix:0.86,mix:0.977
M=$M,cascade:0,cascade:8e-05,cascade:0.00016,cascade:0.0028,cascade:0.0059,cascade:0.012,cascade:0.049
P=third_party/geneval/prompts/evaluation_metadata.jsonl
python scripts/generate.py --family flexar --drafter 113M --target 3B --methods $M --prompts $P --out runs/fx_113M_3B
python scripts/generate.py --family flexar --target 3B --methods ar --prompts $P --out runs/fx_ar_3B
python scripts/generate.py --family flexar --target 113M --methods ar --prompts $P --out runs/fx_ar_113M
python scripts/generate.py --family flexar --drafter 113M --target 3B --methods $M --prompts $P --out runs/fx_113M_3B --export
python scripts/eval_geneval.py --run runs/fx_113M_3B --methods $M --geneval third_party/geneval \
    --model-path checkpoints/geneval_detector
```

553 GenEval prompts × 4 images.

</details>

<details>
<summary><b>Family frontiers</b> (Figure 4)</summary>

<br>

Every pair in `configs/grids.json` (`pairs`: 10 LlamaGen, 6 FlexAR) with
`--methods tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8`, and `ar` for every model, using the commands
above.

</details>

<details>
<summary><b>Speed</b></summary>

<br>

```
python scripts/benchmark_speed.py --family llamagen --drafter B --target L --out B_to_L.json
python scripts/benchmark_speed.py --family llamagen --drafter B --target B --methods ar --out B.json
python src/kv/fx16/run_wallclock_prompts.py make --metadata third_party/geneval/prompts/evaluation_metadata.jsonl \
    --n 10 --warm 1 --out wc_prompts.json
python scripts/benchmark_speed.py --family flexar --drafter 113M --target 3B --prompts-file wc_prompts.json \
    --methods ar,specinfer,tilt-mcsd:0.25,tilt-mcsd:0.5,tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8 \
    --out 113M_to_3B.json
python scripts/benchmark_speed.py --family flexar --drafter 113M --target 113M --prompts-file wc_prompts.json \
    --methods ar --out 113M.json
```

One idle RTX 4090, batch 1, bf16. Baselines and family pairs: the same commands with their method strings and models.

</details>

<a id="tests"></a>

## ✅ Tests

<details>
<summary>Unit and correctness tests</summary>

<br>

```
python -m unittest tests/test_comparison.py tests/test_full_target.py tests/test_metrics.py
python src/tests/test_verifiers.py
python src/tests/test_tilt_mcsd.py
python src/tests/test_tilt_fused.py
python src/tests/test_exact_tree.py all
python src/tests/test_round_baselines.py
python src/kv/test_kv_engine.py --model tiny --device cpu
```

</details>

<a id="citation"></a>

## 📝 Citation

Citation information will be added after the review process.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

This code builds on [LlamaGen](https://github.com/FoundationVision/LlamaGen), FlexAR and FlexTok, the SpecInfer tree-verification scheme, the ADM evaluator for FID and recall, and [GenEval](https://github.com/djghosh13/geneval); we thank their authors for making them available.

<a id="license"></a>

## 📄 License

MIT
