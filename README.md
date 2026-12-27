# RAD3D-Prefix
Paper Link: [https://arxiv.org/abs/2606.17213](https://arxiv.org/abs/2606.17213)
Supplementary material link: https://anonymous.4open.science/api/repo/RAD3D-Prefix-FEC2/file/RAD3D-Prefix_supplementary.pdf 

## 1. Introduction

Vision-language model (VLM) adaptation for radiology report generation (RRG) has largely followed findings from natural-image studies: attach a lightweight projector to a large language model (LLM), or instruction-tune the VLM directly. However, existing 3D RRG approaches commit to a single freeze or fine-tune choice, rather than systematically varying it; consequently, whether the freeze/fine-tune trade-offs established in natural-image studies actually hold for complex 3D CT reports remains untested. We address this gap with a controlled study of LLM adaptation strategies spanning five language models (96.1M to 1.6B parameters) and reveal a notable shift from natural-image paradigms. Driven by the risk of overfitting on limited medical datasets rather than compute constraints, we show that fine-tuning is only beneficial below &asymp;1B parameters; beyond this, freezing the LLM and training a lightweight projection module yields better performance, generalization, and computational efficiency. Building on this finding, we further introduce **RAD3D-Prefix**, a diagnostic-prior conditioning framework that fuses 3D image embeddings with multi-label diagnostic classification logits as an explicit prior, narrowing the semantic gap between volumetric visual features and clinical language using the frozen-LLM regime. Evaluated via clinical scores and a double-blind reader study, RAD3D-Prefix surpasses recent 3D RRG state-of-the-art while using significantly fewer trainable parameters.

### Core Challenges

<div align="center">
<img src="figures/intro.png" alt="Core Challenges" width="500"/> 
</div>

*Figure 1:  Three critical challenges in report generation: (a) Semantic Clinical Gap. (b) Clinical Hallucination. (c) Computational Inefficacy.*

### Controlled Variants Isolate Scale and Freeze Status

<div align="center">
<img src="figures/variants.png" alt="Variants" width="800"/> 
</div>

*Figure 1:  Three variations of the proposed approach: (a) V-1: prefix includes image embeddings and involves LLM fine-tuning (suitable for smaller LLMs), (b) V-2: prefix includes image embeddings with frozen LLM (suitable for larger LLMs), and (c) V-3: prefix includes image embeddings and classification logits with frozen LLM.*

