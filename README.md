# Awesome Representation Interpretability [![Awesome](https://awesome.re/badge.svg)](https://awesome.re) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#-contributing)

**From Hidden-State Reading to Training-Free Steering and Representation-Guided Weight Control.**

A curated list of frontier lab research blogs, foundational papers, and open-source tools focused on understanding and controlling foundation models through their **internal representations and hidden states**.

Unlike broad mechanistic interpretability lists, this repository is organized around a three-stage progression:
1. **Pure Interpretation (Read-Only):** Understanding representation geometry, decomposing features/neurons, and probing internal states.
2. **Training-Free Intervention:** Steering behavior through internal-state edits or representation-guided context selection without altering model weights.
3. **Representation-Guided Parameter-Level Intervention:** Using hidden-state insights to guide permanent weight updates, RL credit assignment, data selection, or localized neuron editing.

---

## Legend & Metadata

- **Source Type:** ![Blog][blog] Frontier Lab / Research Post; ![Paper][paper] Peer-Reviewed Paper; ![Preprint][preprint] arXiv Preprint
- **Ordering:** Within each research subsection, entries are sorted newest first by the paper’s first public submission date or the research post’s original publication date. Paper badges display `arXiv:YYMM`; ordering uses the full date, not the latest revision or conference date. Tools are grouped by release year.
- **Regime:** `Read-Only`, `Training-Free`, `Param-Level`. Read-only analysis may use trained explainers; `Training-Free` denotes frozen target weights during intervention. Training an auxiliary explainer, probe, or SAE is not itself evidence of target-model improvement or recursive self-improvement.
- **Target:** `Neuron`, `Direction`, `Subspace`, `SAE-Feature`
- **Site:** `Residual`, `MLP`, `Attn`, `Weights`, `Activations` (for model-dependent generator layers)
- **Modality:** `DiT`, `Omni`, `Multimodal`, `Vision`, `VLA` *(omitted for text-only LLMs)*

---

## Contents
- [Recommended Reading Order (Start Here)](#-recommended-reading-order-start-here)
- [Frontier Labs & Research Hubs](#-frontier-labs--research-hubs)
- [Part I: Pure Interpretation (Read-Only)](#-part-i-pure-interpretation-read-only)
  - [1.1 Representation Geometry & Subspaces](#11-representation-geometry--subspaces)
  - [1.2 Neurons, Features & Dictionary Learning](#12-neurons-features--dictionary-learning)
  - [1.3 Probing & Internal State Decoding](#13-probing--internal-state-decoding)
- [Part II: Training-Free / Inference-Time Intervention](#-part-ii-training-free--inference-time-intervention)
  - [2.1 Global Activation Steering & Feature Clamping](#21-global-activation-steering--feature-clamping)
  - [2.2 Selective & Conditional Intervention](#22-selective--conditional-intervention)
- [Part III: Representation-Guided Parameter-Level Intervention](#-part-iii-representation-guided-parameter-level-intervention)
  - [3.1 Closed-Form Editing & Weight Orthogonalization](#31-closed-form-editing--weight-orthogonalization)
  - [3.2 Representation-Guided Fine-Tuning, RL & Unlearning](#32-representation-guided-fine-tuning-rl--unlearning)
  - [3.3 Interpretability-Guided Data Selection](#33-interpretability-guided-data-selection)
  - [3.4 Localized Neuron & Subspace Updating](#34-localized-neuron--subspace-updating)
- [Part IV: Evaluation, Surveys & Tools](#-part-iv-evaluation-surveys--tools)
- [Contributing](#-contributing)

---

## 🧭 Recommended Reading Order (Start Here)

If you are new to this area, read these six milestones in order before browsing the reverse-chronological catalog below:

1. **Why features overlap:** [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) *(Anthropic, 2022)* — The foundational theory of polysemanticity and linear geometry.
2. **How to decompose hidden states:** [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) *(Anthropic, 2024)* — Shows how Sparse Autoencoders extract interpretable features at frontier scale.
3. **How to decode latent thoughts:** [A Global Workspace in Language Models (J-Lens)](https://www.anthropic.com/research/global-workspace) *(Anthropic, 2026)* — Introduces Jacobian-based J-space decoding for verbalizable internal states.
4. **How to steer without training:** [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) *(NeurIPS 2024)* — The clearest demonstration of linear direction steering and ablation.
5. **How to intervene selectively:** [Programming Refusal with Conditional Activation Steering (CAST)](https://arxiv.org/abs/2409.05907) *(ICLR 2025)* — Moves from blunt global steering to conditional, input-aware control.
6. **How to turn insights into weight updates:** [Circuit Breakers (Representation Rerouting)](https://arxiv.org/abs/2406.04313) *(2024)* or [Persona Vectors](https://www.anthropic.com/research/persona-vectors) *(Anthropic, 2025)* — Shows how hidden-state signals guide permanent parameter-level control.

---

## 🏢 Frontier Labs & Research Hubs

| Organization | Primary Hub / Blog | Core Focus in Representation Interpretability |
| :--- | :--- | :--- |
| **Anthropic** | [Transformer Circuits](https://transformer-circuits.pub/), [Alignment Science](https://alignment.anthropic.com/) | Superposition, SAEs, J-Lens (Global Workspace), Persona Vectors, Assistant Axis, Neuron Basis |
| **OpenAI** | [OpenAI Research](https://openai.com/research/) | TopK SAEs, Scaling Laws for Dictionary Learning, Automated Interpretability |
| **Google DeepMind** | [Mechanistic Interpretability](https://deepmind.google/research/) | Gemma Scope (JumpReLU SAEs), Open-Weight Feature Suites, Pragmatic Interp |
| **Transluce** | [Research](https://transluce.org/research) | Activation Oracles, Predictive Concept Decoders, Oversight Assistants |
| **EleutherAI** | [EleutherAI Blog](https://blog.eleuther.ai/) | Open-Source SAE Tooling, Automated Feature Explanations, Representation Geometry |
| **Goodfire** | [Goodfire Research](https://www.goodfire.com/research) | Neuron Communities, Neuron Basis, Manifold Steering, Block-Sparse Featurizers |
---

## 🔍 Part I: Pure Interpretation (Read-Only)
*Observing, decomposing, and decoding information encoded in hidden states without altering model behavior.*

### 1.1 Representation Geometry & Subspaces
- ![Preprint][preprint] **[arXiv:2612]** [TRIM: Training-Free Retrieval from Intermediate Model States](https://arxiv.org/abs/2612.29933)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual / Attn`
  - *TL;DR:* Compares token matching, attention-based pooling and geometric calibration at frozen encoder exits, separating retrieval evidence distributed across shallow tokens from aggregation and scoring problems at later layers.
- ![Preprint][preprint] **[arXiv:2612]** [Characterizing Paraphrase Inconsistency through Representational Geometry in LLM-Based Clinical Triage](https://arxiv.org/abs/2612.27016)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Uses layerwise logit-lens readouts and distances to class boundaries to characterize triage-label instability across meaning-preserving paraphrases; the analysis diagnoses late-layer geometry rather than demonstrating a clinical intervention.
- ![Preprint][preprint] **[arXiv:2612]** [The Finite Convex Geometry of Text Embeddings](https://arxiv.org/abs/2612.26809)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Activations`
  - *TL;DR:* Fits data-grounded convex archetypes to text-encoder embeddings and compares affine readouts; shared-document mixture coefficients align independently fitted dictionaries and transfer relative scores, without claiming neuron identity or causal cross-model control.
- ![Preprint][preprint] **[arXiv:2612]** [Universality in LLM representations](https://arxiv.org/abs/2612.11262)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Coarse-grains residual activity along the token axis and analyzes frequency modes, finding cross-lingual alignment concentrated in long-range patterns and empirical scale-invariance signatures in three model families.
- ![Blog][blog] **[Stanford Hazy Research, 2026-11-25]** [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Fits a closed-form rotation and scale between frozen LLMs, then swaps factual-recall hidden states to test functional interchangeability across models rather than geometric similarity alone.
- ![Preprint][preprint] **[arXiv:2611]** [Interpretability Is Not Model-Specific](https://arxiv.org/abs/2611.12675)
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Transfers refusal directions and correctness/sentiment readouts through residual-stream maps fitted on unlabeled prompts, showing that transfer depends on coverage of the tool’s operating region across 110 model pairs.
- ![Preprint][preprint] **[arXiv:2610]** [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Develops a theoretical foundation for the Jacobian Lens and introduces $\omega$-J-lenses to isolate information processing across different temporal scales in LLMs.
- ![Preprint][preprint] **[arXiv:2610]** [A Theory of Platonic Representations in Language Models](https://arxiv.org/abs/2610.07168) ([Code](https://github.com/d-doshi/platonic.git))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Models hierarchical shared-abstract vs. surface-specific structure via a Multilingual Random Hierarchy Model and belief propagation, explaining mid-layer cross-lingual similarity, distinguishing geometric similarity from coordinate alignment, and introducing layerwise novelty to isolate newly computed abstract representations.
- ![Paper][paper] **[NeurIPS 2026 Poster, arXiv:2605]** [Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology](https://arxiv.org/abs/2605.14258) ([Poster](https://neurips.cc/virtual/2026/poster/153532))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Fully eigendecomposes per-layer residual Jacobians of three production-scale LLMs, finding a learned depth gradient from non-normal, rotation-dominated early layers to near-symmetric late layers and a cumulative low-rank bottleneck that funnels perturbations into a few residual dimensions.
- ![Paper][paper] **[NeurIPS 2026, arXiv:2604]** [A Mechanistic Analysis of Looped Reasoning Language Models](https://arxiv.org/abs/2604.11791)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual / Attn`
  - *TL;DR:* Shows that in many looped LMs each layer of the recurrent block converges to its own fixed point, so latent states follow a consistent cycle; attention behavior then stabilizes and each iteration repeats the stages of inference of a feedforward model.
- ![Preprint][preprint] **[arXiv:2511]** [Correcting Mean Bias in Text Embeddings: A Refined Renormalization with Training-Free Improvements on MMTEB](https://arxiv.org/abs/2511.11041)
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Shows that sentence embedding models share a near-constant mean vector in their outputs and projects it out without training, which improves MMTEB classification for all 38 tested models (29 significantly), while full PCA whitening hurts every model.
- ![Paper][paper] **[ICLR 2026, arXiv:2510]** [Into the Rabbit Hull: From Task-Relevant Concepts in DINO to Minkowski Geometry](https://arxiv.org/abs/2510.08638) ([Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa68d2dfd8eb6202e7902586197f7629-Abstract-Conference.html), [Project](https://kempnerinstitute.github.io/dinovision/))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`; `Modality: Vision`
  - *TL;DR:* Proposes the Minkowski Representation Hypothesis, showing that vision transformer tokens form convex mixtures of archetypes rather than purely sparse linear combinations.
- ![Paper][paper] **[NeurIPS 2025, arXiv:2503]** [Projecting Assumptions: The Duality Between Sparse Autoencoders and Concept Geometry](https://arxiv.org/abs/2503.01822)
  - `Regime: Read-Only`; `Target: SAE-Feature / Subspace`; `Site: Residual`
  - *TL;DR:* Recasts SAEs as bilevel optimization problems to show how architectural choices implicitly dictate which concept geometries can be recovered.
- ![Paper][paper] **[ICML 2024, arXiv:2405]** [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`; `Modality: Multimodal`
  - *TL;DR:* Argues that neural networks across different architectures and modalities (vision and language) are converging toward a shared statistical model of reality in their internal representation spaces as scale increases.
- ![Paper][paper] **[ICML 2024, arXiv:2311]** [The Linear Representation Hypothesis and the Geometry of Large Language Models](https://arxiv.org/abs/2311.03658)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Formalizes the Linear Representation Hypothesis using a causal inner product that unifies probing, steering, and subspace geometry.
- ![Paper][paper] **[COLM 2024, arXiv:2310]** [The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets](https://arxiv.org/abs/2310.06824)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Demonstrates that LLMs linearly encode the truth value of factual statements in a unified subspace that generalizes across diverse datasets.
- ![Blog][blog] **[Anthropic, 2022-09-14]** [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Explains how feature sparsity drives neural networks to pack more features than dimensions in almost-orthogonal directions, causing polysemanticity.

### 1.2 Neurons, Features & Dictionary Learning
- ![Preprint][preprint] **[arXiv:2612]** [A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2](https://arxiv.org/abs/2612.31026) ([Code](https://github.com/punktiert/latent-earth-one-block))
  - `Regime: Read-Only`; `Target: Neuron / Direction / SAE-Feature`; `Site: MLP`; `Modality: DiT`
  - *TL;DR:* Compares native neurons, directions and dictionary features at independently marked chimney locations in FLUX.2 [dev] block s2, then finds that mean-clamping the strongest readouts across denoising leaves most chimneys visible.
- ![Blog][blog] **[Anthropic, 2026-12-18]** [How many neurons does a model use to store someone’s birthday?](https://transformer-circuits.pub/2026/birthyears/index.html) ([Methods](https://transformer-circuits.pub/2026/birthyears/methods.md))
  - `Regime: Read-Only`; `Target: Neuron / Direction`; `Site: MLP / Residual`
  - *TL;DR:* Pairs J-lens readouts with routed-expert ablations in Nemotron 3 Ultra, finding that restoring one neuron often recovers birth-year evidence for famous people while less familiar names typically need many neurons.
- ![Preprint][preprint] **[arXiv:2612]** [SAEarth: Interpreting Earth Embeddings with Sparse Representations and LLM Agents](https://arxiv.org/abs/2612.27330) ([Code](https://github.com/ruaruaxu/saearth))
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Activations`; `Modality: Vision`
  - *TL;DR:* Trains Matryoshka sparse dictionaries on AlphaEarth and TESSERA embeddings and uses image-and-activation queries to iteratively describe features; evaluates held-out explanatory fidelity and predictive retention without changing the source encoders.
- ![Preprint][preprint] **[arXiv:2612]** [Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation](https://arxiv.org/abs/2612.25014) ([Code](https://github.com/mohamed-bal/relay-or-counterweight-paper))
  - `Regime: Read-Only / Training-Free`; `Target: Neuron / Subspace`; `Site: Attn / MLP / Residual`
  - *TL;DR:* Separates an ablation’s direct effect from downstream responses in toy networks and Pythia; shared training noise and normalization can create opposition, which need not reduce total error, and failed preregistered predictions are reported explicitly.
- ![Preprint][preprint] **[arXiv:2612]** [Predictive Sparse Autoencoders: A JEPA Objective for Mechanistic Interpretability of Time-Series Foundation Models](https://arxiv.org/abs/2612.19921)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Activations`; `Modality: Time Series`
  - *TL;DR:* Jointly trains an SAE and a predictor of future sparse codes on frozen time-series-model activations; discarding the predictor at inference leaves a standard dictionary with improved temporal-concept decodability and targeted-ablation isolation.
- ![Preprint][preprint] **[arXiv:2612]** [DiffNeuron: Decoding Latent Differential Knowledge in Vision Foundation Models](https://arxiv.org/abs/2612.14741) ([Repository (code forthcoming)](https://github.com/hongyi-lab/DiffNeuron))
  - `Regime: Read-Only`; `Target: Neuron / Subspace`; `Site: Residual`; `Modality: Vision`
  - *TL;DR:* Selects native feature dimensions in frozen vision encoders using labeled differential selectivity, then scores anomalies and changes by sparse reference-observation distances; recurring dimensions are tested for cross-task transfer.
- ![Preprint][preprint] **[arXiv:2612]** [Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations](https://arxiv.org/abs/2612.14001)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Activations`; `Modality: Vision`
  - *TL;DR:* Searches fixed subsets of native feature maps in frozen vision encoders and tests them with freshly trained decoders, finding rare, non-unique sparse supports that retain strong segmentation performance without changing the representation basis.
- ![Preprint][preprint] **[arXiv:2611]** [Sparse-to-Sparse Feature Learning for Cross-Layer Analysis and Steering](https://arxiv.org/abs/2611.33640)
  - `Regime: Read-Only / Training-Free`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Learns sparse codes that predict the next layer’s sparse code, anchored by an output-distribution objective, and evaluates cross-layer correspondence and feature interventions at matched output KL.
- ![Blog][blog] **[Anthropic, 2026-11-23]** [Returning to the Neuron Basis for Interpretability, Part 1](https://alignment.anthropic.com/2026/neuron-basis-theory/)
  - `Regime: Read-Only`; `Target: Neuron`; `Site: MLP`
  - *TL;DR:* Revisits individual MLP neurons using J-lens readouts, showing that true multi-concept neurons are rarer than assumed and retain consistent meaning.
- ![Blog][blog] **[Goodfire, 2026-11-17]** [Discovering Neuron Communities in Language Models](https://www.goodfire.com/research/neuron-communities)
  - `Regime: Read-Only`; `Target: Neuron`; `Site: MLP`
  - *TL;DR:* Uses large-scale gradient attribution and graph community detection to uncover small, unsupervised groups of MLP neurons (<10 neurons) that are causally necessary and sufficient for behaviors like arithmetic, copying, and grammatical agreement.
- ![Blog][blog] **[Goodfire, 2026-11-10]** [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
  - `Regime: Read-Only`; `Target: Neuron`; `Site: MLP`
  - *TL;DR:* Studies sparsity, causal computational roles, and predictive natural-language neuron descriptions in Qwen3.6-35B-A3B, providing empirical evidence for analyzing native MLP neurons alongside learned feature dictionaries.
- ![Blog][blog] **[Goodfire, 2026-10-15]** [Neural Networks Are Already Clean](https://already-clean.goodfire.com/)
  - `Regime: Read-Only`; `Target: Neuron`; `Site: MLP`
  - *TL;DR:* Challenges the assumption that superposition makes individual neurons unreadable, showing that most neurons in modern LLMs (e.g., Qwen3) are already clean and sparse enough to serve as an interpretable basis.
- ![Paper][paper] **[NeurIPS 2026 Poster, arXiv:2606]** [DifFRACT: Diffusion Feature Reconstruction and Attribution for Circuit Tracing](https://arxiv.org/abs/2606.15796) ([Poster](https://neurips.cc/virtual/2026/poster/150450), [Code](https://github.com/Artalmaz31/DifFRACT))
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual / MLP`; `Modality: DiT`
  - *TL;DR:* Trains timestep-conditioned transcoders and SAEs on dual-stream DiTs (FLUX.1, SD3.5) to trace cross-layer visual and textual feature circuits.
- ![Blog][blog] **[Google DeepMind, 2025-12-19]** [Gemma Scope 2: helping the AI safety community deepen understanding of complex language model behavior](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual / MLP`
  - *TL;DR:* Releases SAEs and transcoders across the Gemma 3 family, including tools for instruction-tuned models and cross-layer analysis of multi-step behaviors such as refusals and jailbreaks.
- ![Paper][paper] **[NeurIPS 2025, arXiv:2506]** [From Flat to Hierarchical: Extracting Sparse Representations with Matching Pursuit (MP-SAE)](https://arxiv.org/abs/2506.03093)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Unrolls Matching Pursuit into a sequential SAE encoder (MP-SAE) to extract hierarchical and nonlinearly accessible features.
- ![Preprint][preprint] **[arXiv:2503]** [TIDE: Temporal-Aware Sparse Autoencoders for Interpretable Diffusion Transformers in Image Generation](https://arxiv.org/abs/2503.07050)
  - `Regime: Read-Only / Training-Free`; `Target: SAE-Feature`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Introduces timestep-modulated SAEs inspired by adaLN to handle shifting activation distributions across denoising steps in DiTs (e.g., PixArt-α).
- ![Preprint][preprint] **[arXiv:2410]** [One-Step is Enough: Sparse Autoencoders for Text-to-Image Diffusion Models](https://arxiv.org/abs/2410.22366)
  - `Regime: Read-Only / Training-Free`; `Target: SAE-Feature`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Extends SAEs to SDXL and FLUX-schnell, demonstrating that single-step activations suffice to extract causally steerable visual features.
- ![Paper][paper] **[DeepMind, arXiv:2408]** [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual / MLP / Attn`
  - *TL;DR:* Releases a comprehensive open-weight suite of JumpReLU SAEs trained across every layer and sublayer of Gemma 2 models.
- ![Paper][paper] **[NeurIPS 2024, arXiv:2406]** [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: MLP`
  - *TL;DR:* Replaces MLP layers with sparse transcoders mapping pre-MLP to post-MLP activations, enabling input-invariant feature-level circuit analysis.
- ![Paper][paper] **[OpenAI, arXiv:2406]** [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Introduces TopK SAEs and establishes scaling laws for training sparse dictionaries up to 16M latents on GPT-4 activations.
- ![Blog][blog] **[Anthropic, 2024-05-21]** [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
  - `Regime: Read-Only / Training-Free`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Scales Sparse Autoencoders to Claude 3 Sonnet, extracting millions of monosemantic features and demonstrating causal steering.
- ![Blog][blog] **[Anthropic, 2023-10-05]** [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: MLP`
  - *TL;DR:* Applies sparse autoencoders to a one-layer transformer to decompose polysemantic MLP activations into interpretable, monosemantic features.
- ![Paper][paper] **[ICLR 2024, arXiv:2309]** [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600)
  - `Regime: Read-Only`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* One of the earliest academic demonstrations that dictionary learning via SAEs resolves polysemanticity and uncovers causal features in LLMs.

### 1.3 Probing & Internal State Decoding
- ![Preprint][preprint] **[arXiv:2612]** [Certified Taps: Private White-Box Monitoring for Agentic Supply Chains](https://arxiv.org/abs/2612.31144) ([Code](https://github.com/trate3/certified-taps))
  - `Regime: Read-Only`; `Target: Direction`; `Site: Activations`
  - *TL;DR:* Compares pooled activation probes, chain-of-thought monitors and black-box judges on agent reward hacking in ImpossibleBench, testing how withholding tool traces changes the evidence available to external monitors.
- ![Preprint][preprint] **[arXiv:2612]** [CoTWatch: Activation Oracles as Chain-of-Thought Monitors](https://arxiv.org/abs/2612.30946) ([Data & models](https://huggingface.co/collections/namazifard/cotwatch), [Code](https://github.com/namazifard/cotwatch))
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Activations`
  - *TL;DR:* Tests activation oracles and probes on seven behaviors forecast from partial reasoning traces, showing that a change of data source can preserve ranking while sharply reducing specificity at a fixed alarm threshold.
- ![Preprint][preprint] **[arXiv:2612]** [A Tiny Head Is All You Need: Quality Estimation Head for Frozen LLMs](https://arxiv.org/abs/2612.30741)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Trains TokenGauge on next-token data to score candidate tokens from a frozen model’s final hidden state and each token’s unembedding vector, evaluating calibration and hallucination detection in translation.
- ![Preprint][preprint] **[arXiv:2612]** [MINT: Online Monitoring of Model Internals During Distributed LLM Training](https://arxiv.org/abs/2612.29748) ([Repository](https://github.com/ProjectDMX/DMI))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Activations / Attn`
  - *TL;DR:* Streams hidden states and router logits from distributed MoE pretraining to track intrinsic dimension, participation ratio and routing changes, and tests whether internal signals flag faults missed by aggregate loss.
- ![Preprint][preprint] **[arXiv:2612]** [To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges](https://arxiv.org/abs/2612.29341)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Audits RL-induced motivated biases with CoT monitors and activation verbalizers; adding an output-only quality judge can make biased policies harder for Oracle Lens, Activation Oracles and NLAs to flag, without establishing failure of all white-box methods.
- ![Preprint][preprint] **[arXiv:2612]** [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Activations / Attn`
  - *TL;DR:* Audits latent agent-to-agent channels with causal ablations, vocabulary decodability and attention utilization under matched baselines; evaluated training-free handoffs often contribute little accuracy, while a trained fusion channel has task-dependent gains.
- ![Preprint][preprint] **[arXiv:2612]** [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](https://arxiv.org/abs/2612.28745)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Combines a multiband step-zero harm probe with an unmasked compliance probe after denoising; offline refusal ablation supplies probe-training examples, while deployed target weights stay intact and flagged outputs are replaced with refusals.
- ![Preprint][preprint] **[arXiv:2612]** [Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning](https://arxiv.org/abs/2612.29452) ([Code](https://github.com/MingyuJ666/InterpReasoning))
  - `Regime: Read-Only`; `Target: Neuron / Subspace`; `Site: Attn / MLP`
  - *TL;DR:* Fits linear probes to attention heads or MLP neurons in a frozen reader of another model’s written solution, using predicted correctness to weight votes and stop sampling.
- ![Blog][blog] **[Anthropic, 2026-12-15]** [Active concealment of information](https://alignment.anthropic.com/reports/active-concealment-of-information/)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Uses template-lens and natural-language-autoencoder readouts to investigate concealment not verbalized in agent reasoning; compares white-box flags with CoT judgments and reports monitoring alongside environment and grading changes, without isolating their causal contributions.
- ![Preprint][preprint] **[arXiv:2612]** [Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs](https://arxiv.org/abs/2612.24521)
  - `Regime: Read-Only`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Transfers story-level false-belief probes unchanged to outdated-photograph controls, showing that high belief-decoding AUROC need not identify mental-state-specific representations; transfer depends on story format and single-site steering remains inconclusive.
- ![Preprint][preprint] **[arXiv:2612]** [PairLens: Uncloaking the Secret Representation Space of Linearly Obfuscated LLMs](https://arxiv.org/abs/2612.24450)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Uses matched states of original and linearly obfuscated checkpoints to recover their shared residual-space transform, then applies state inversion to reconstruct tokens; analyzes privacy limits of linear obfuscation under explicit checkpoint-access assumptions.
- ![Preprint][preprint] **[arXiv:2612]** [SIEVE: Scalable Interpretability & EValuation Engine](https://arxiv.org/abs/2612.24307)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Orchestrates activation serving, provenance-tracked datasets, and probe-training sweeps; a Petri case study gives auditors J-lens word readouts and finds a modest aggregate peak-score gain, with wide per-size uncertainty and an unbalanced historical-control design.
- ![Preprint][preprint] **[arXiv:2612]** [WAMU: Understanding How World Action Models Use Video Representations to Generalize](https://arxiv.org/abs/2612.21654)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Attn / Activations`; `Modality: Video / World Model`
  - *TL;DR:* Separates video-state decodability from action-stream use across nine world-action models; read-subspace projections and cross-model stitching identify coupling effects, while a single-pass attention statistic tracks OOD success within coupling families.
- ![Preprint][preprint] **[arXiv:2612]** [Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap](https://arxiv.org/abs/2612.20932)
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Activations`
  - *TL;DR:* Fits an answer-key-supervised competence probe on pooled frozen policy states and weights predicted error by verifier acceptance to audit RLVR; alarms are reconstructed from training logs, without changing rewards or establishing an online mitigation loop.
- ![Preprint][preprint] **[arXiv:2612]** [Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing](https://arxiv.org/abs/2612.18312)
  - `Regime: Read-Only`; `Target: Direction`; `Site: Activations`
  - *TL;DR:* Trains a final-input-token hidden-state probe on a frozen backbone to route queries between tool-free and tool-integrated reasoning; uncertain cases use a short draft and entropy cascade, reducing unnecessary policy dispatch in single-turn tasks.
- ![Preprint][preprint] **[arXiv:2612]** [LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring](https://arxiv.org/abs/2612.12681)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Pools latent multi-agent trajectories and maps them into a frozen Llama Guard to score harmful-compliance risk before a decision; a threshold triggers a safety instruction, without updating the collaborating agents.
- ![Blog][blog] **[Goodfire, 2026-12-07]** [Frontier safety monitors for Kimi K3.1 Pro](https://www.goodfire.com/research/kimi-k3-1-monitors) ([Code](https://github.com/goodfire-ai/goodfire-monitor), [Probes (gated)](https://huggingface.co/Goodfire/kimi-k3.1-monitors), [Monitor Card](https://static.goodfire.ai/kimi-monitors/goodfire_kimi_monitor_card.pdf))
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Reads layer-48 residual activations with covariance and rolling-max probes to monitor misuse, unauthorized actions, and reward hacking; policy-judge escalation or logging provides runtime oversight without target-weight updates.
- ![Preprint][preprint] **[arXiv:2612]** [Do LLM Agents Know When They Will Fail? Probing Trajectory-Level Outcome Signals in Interactive Decision-Making](https://arxiv.org/abs/2612.09388)
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Decodes trajectory outcomes from residual states across five models on WebShop and ALFWorld; limited activation-patching tests on Qwen2.5-72B in WebShop yield no reward improvement, separating outcome decodability from demonstrated causal control.
- ![Preprint][preprint] **[arXiv:2612]** [When Text Lies, Patches Don't: Jacobian Lenses for Object Hallucination Detection in Multimodal LLMs](https://arxiv.org/abs/2612.04517) ([Project](https://aimagelab.github.io/JAMES/), [Code](https://github.com/aimagelab/JAMES))
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual / Activations`; `Modality: Vision-Language`
  - *TL;DR:* Fits a visual Jacobian lens to read patch evidence across layers, then combines it with the decoding state of each object mention in a linear detector for caption hallucinations.
- ![Preprint][preprint] **[arXiv:2612]** [Interpreting and Steering Visual Tokens through the Verbal Workspace of Vision-Language Models](https://arxiv.org/abs/2612.08118)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`; `Modality: Multimodal / Vision`
  - *TL;DR:* Applies text-fitted Jacobian lenses to visual-token residuals in four VLMs, then tests named-concept deletion, swapping, and injection; local edits depend on attention, while target weights remain frozen.
- ![Preprint][preprint] **[arXiv:2611]** [Can Latent Reasoning Drive LLM Outputs Without a Trace?](https://arxiv.org/abs/2611.31015)
  - `Regime: Read-Only / Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Uses auxiliary hidden-state step prediction to train deeper complete latent reasoning, then applies activation patching to show that hidden objectives can determine answers before visible CoT while evading output-only monitoring.
- ![Blog][blog] **[Goodfire, 2026-11-20]** [Interpreting Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual / MLP / Attn`
  - *TL;DR:* Decomposes information flow across attention-residual blocks and recurrent loops, identifies coordination through outlier activations, and compares intermediate-state decoding with logit, tuned, Jacobian, and coda lenses.
- ![Preprint][preprint] **[arXiv:2611]** [Probing the "Conscious" Mind: Selective Access and Global Workspace in Vision-Language Models](https://arxiv.org/abs/2611.26590)
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Activations / Residual`; `Modality: Vision-Language`
  - *TL;DR:* Maps vision-encoder and language-decoder states into a shared vocabulary with MC-Lens, testing selective concept access through counterfactual edits and tracking its emergence during multimodal alignment.
- ![Preprint][preprint] **[arXiv:2611]** [Evaluating and Improving Natural Language Autoencoders](https://arxiv.org/abs/2611.19507) ([Research blog, Dec 11](https://www.lesswrong.com/posts/MPrF5Smyrkz98vMxB/evaluating-and-improving-natural-language-autoencoders), [Lab update](https://transformer-circuits.pub/2026/december-update/index.html))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Evaluates NLA verbalizations on latent knowledge and auditing tasks, and combines multilayer inputs, context pooling, and factuality supervision to improve an auxiliary explainer; longer reconstruction-reward training can hurt some audits without changing the audited model.
- ![Preprint][preprint] **[arXiv:2611]** [Do Probing and Steering Favor the Same Directions Within and Across Language Models?](https://arxiv.org/abs/2611.19499)
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Compares probing and steering along a continuous family of covariance-adjusted directions at matched neutral-text KL divergence, finding distinct optima for truthfulness and sentiment and different cross-model transfer behavior for the two roles.
- ![Blog][blog] **[LessWrong, 2026-11-11]** [The Chain Lens [interim]](https://www.lesswrong.com/posts/Nr6fksEqqxNpdz6rk/the-chain-lens-interim)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Extends single-token lenses (like J-Lens) to multi-token concept and intermediate computation readouts without extra training by contrastively decoding through an existing Multi-Token Prediction (MTP) head.
- ![Preprint][preprint] **[arXiv:2611]** [MicroLens: Read, Trace, and Rewire the Residual Stream with Two Lenses](https://arxiv.org/abs/2611.13322) ([Code](https://github.com/Ni2002ka/residual_stream_vis))
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Combines dual-lens activation readouts (Logit Lens and J-Lens), causal tracing, and direct cell-level activation editing/rewiring into an interactive residual-stream analysis framework.
- ![Blog][blog] **[LessWrong, 2026-11-04]** [Model's "emotions" noticeably change when they take risky actions](https://www.lesswrong.com/posts/PYcqf9DBMGjTyJSjg/model-s-emotions-noticeably-change-when-they-take-risky-1) ([Code](https://github.com/gutenbergpbc/emotion-vectors))
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Reports emotion-vector signals preceding reward hacking across coding, sales, and long-horizon agent traces, alongside exploratory activation-steering experiments that alter risky-action rates.
- ![Preprint][preprint] **[arXiv:2610]** [Monitoring Latent Reasoning in Looped Language Models](https://arxiv.org/abs/2610.18127)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Applies a five-lens inspection protocol to eight looped LMs from four families, separating carry loops (Ouro, LoopUS), which pass the prompt only through the looped state, from re-read loops (Parcae, Rec-OLMo, Huginn), which re-supply it every iteration.
- ![Blog][blog] **[LessWrong, 2026-10-08]** [J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace) ([Code](https://github.com/safety-research/jpp_lens))
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Upgrades workspace lenses by combining clustered expert Jacobian Filtering, LRP backward passes, and non-semantic Readout Filtering, substantially improving recall of intermediate latent variables.
- ![Preprint][preprint] **[arXiv:2610]** [Telling FIBS: Probes Effectively Detect Sabotage and Catch Unverbalized Deception](https://arxiv.org/abs/2610.12445) ([Code](https://github.com/AlignmentResearch/fibs-probes))
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Introduces the FIBS falsehood dataset and probes aggregating activations across layers and tokens, demonstrating generalization from contextual falsehood detection to agent sabotage and introspective deception that cannot be determined from visible transcripts alone.
- ![Preprint][preprint] **[arXiv:2612]** [MIA: Runtime-Reconfigurable Access to Model Internals in LLM Inference Engines](https://arxiv.org/abs/2612.22967) ([Code](https://github.com/IBM/vLLM-Hook))
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Activations / Attn`
  - *TL;DR:* Adds per-request capture and steering routes to CUDA-graph vLLM serving, with a scheduler for heterogeneous internal-state requests and an asynchronous courier; runtime hooks read or write activations without target-weight updates.
- ![Preprint][preprint] **[arXiv:2609]** [Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations](https://arxiv.org/abs/2609.19101) ([Data](https://huggingface.co/datasets/Goodfire/reward-hack-data))
  - `Regime: Read-Only`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses difference-of-means directions in internal activations to detect reward hacking, predict subsequent hacking actions from CoT activations, and discover undesirable behaviors missed by text-based monitors.
- ![Preprint][preprint] **[arXiv:2609]** [Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?](https://arxiv.org/abs/2609.01924)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Extends the J-Lens to looped models via virtual unrolling and finds a workspace in Ouro and Huginn whose access differs: Ouro rebuilds workspace content every loop, while Huginn carries it forward but reads, writes, and ablations act only within a window of about two recurrences.
- ![Preprint][preprint] **[arXiv:2609]** [Read-Best Is Not Steer-Best: A Probing–Steering Layer Dissociation in Omni-Modal Large Language Models](https://arxiv.org/abs/2609.22135)
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Residual`; `Modality: Omni`
  - *TL;DR:* Analyzes Qwen2.5-Omni, Phi-4-Multimodal, and MiniCPM-o across text, audio, and vision, revealing shared cross-modal subspaces and a systematic dissociation between optimal probing layers and optimal steering layers.
- ![Blog][blog] **[Transluce, 2026-08-20]** [Scaling Activation Oracles to Trillion-Parameter Models](https://transluce.org/scaling-activation-oracles)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Trains activation-conditioned oversight assistants at up to 1.1T-parameter scale using layer-matched activation patching and behavior-prediction data, evaluating tasks including coding-agent reward-hacking detection.
- ![Blog][blog] **[Alignment Forum, 2026-08-05]** [R-lens: Making J-lens More Faithful on Early Layers](https://www.alignmentforum.org/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Replaces standard backpropagation with Layer-wise Relevance Propagation (LRP) rules when estimating layer Jacobians, suppressing backward noise compounding and surfacing early-layer concepts missed by J-Lens.
- ![Blog][blog] **[Anthropic, 2026-07-06]** [A Global Workspace in Language Models (J-Lens, Template Lens & Oracle Lens)](https://www.anthropic.com/research/global-workspace) ([Full Paper](https://transformer-circuits.pub/2026/workspace/))
  - `Regime: Read-Only / Training-Free / Param-Level`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Introduces the Jacobian Lens (J-Lens) to decode verbalizable "global workspace" representations across layers, alongside Template Lens and Oracle Lens for multi-token and complex concept readouts, plus causal steering and counterfactual reflection training.
- ![Paper][paper] **[NeurIPS 2026 Poster, arXiv:2605]** [Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs](https://arxiv.org/abs/2605.13737) ([Poster](https://neurips.cc/virtual/2026/poster/150351), [Code](https://github.com/ngquangtrung57/imavb))
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Residual`; `Modality: Omni`
  - *TL;DR:* Compares hidden-state probes with logit-lens readouts and actual rejections of misleading audio or visual premises on IMAVB, testing probe-guided logit adjustment as a diagnostic intervention.
- ![Blog][blog] **[Anthropic, 2026-05-07]** [Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations](https://transformer-circuits.pub/2026/nla/index.html) ([Blog](https://www.anthropic.com/research/natural-language-autoencoders), [Code](https://github.com/kitft/natural_language_autoencoders))
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Trains activation verbalizers and reconstructors through a natural-language bottleneck to inspect and edit activation content; explanations support auditing but can confabulate and are costly to produce.
- ![Paper][paper] **[EMNLP 2026, arXiv:2604]** [Contrastive Attribution in the Wild: An Interpretability Analysis of LLM Failures on Realistic Benchmarks](https://arxiv.org/abs/2604.17761) ([Proceedings](https://aclanthology.org/2026.emnlp-main.2003/), [Code](https://github.com/microsoft/Debug-XAI))
  - `Regime: Read-Only`; `Target: Direction / Subspace`; `Site: Residual / Activations`
  - *TL;DR:* Propagates the logit gap between an erroneous token and a correct alternative through hidden states and input embeddings, using batched attribution graphs to diagnose failures on long benchmark prompts.
- ![Blog][blog] **[Anthropic, 2026-04-02]** [Emotion Concepts and Their Function in a Large Language Model](https://www.anthropic.com/research/emotion-concepts-function) ([Full Paper](https://transformer-circuits.pub/2026/emotions/index.html), [arXiv:2604](https://arxiv.org/abs/2604.07729))
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Identifies emotion-concept directions in Claude Sonnet 4.5 and causally tests their effects on reward hacking, blackmail, and sycophancy through activation steering, including interventions on desperation and calm representations.
- ![Preprint][preprint] **[arXiv:2601]** [DRIFT: Detecting Representational Inconsistencies for Factual Truthfulness](https://arxiv.org/abs/2601.14210)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Trains small probes (3M–37M parameters) on intermediate hidden states to detect hallucinations in parallel with generation at under 0.1% overhead, reaching state-of-the-art AUROC in 10 of 12 settings and transferring across datasets without retraining.
- ![Paper][paper] **[NeurIPS 2026 Poster, arXiv:2512]** [Predictive Concept Decoders: Training Scalable End-to-End Interpretability Assistants](https://arxiv.org/abs/2512.15712) ([Blog](https://transluce.org/pcd), [Poster](https://neurips.cc/virtual/2026/poster/154727))
  - `Regime: Read-Only`; `Target: SAE-Feature / Subspace`; `Site: Residual`
  - *TL;DR:* Compresses activations into a sparse concept bottleneck that an assistant uses to predict model behavior, surfacing hidden hints, injected concepts, and jailbreak-related information without relying on target self-reports.
- ![Blog][blog] **[Anthropic, 2024-04-23]** [Simple Probes Can Catch Sleeper Agents](https://www.anthropic.com/research/probes-catch-sleeper-agents)
  - `Regime: Read-Only`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Shows that simple linear probes trained on internal activations can detect backdoored and deceptive "sleeper agent" behaviors with high AUROC.
- ![Paper][paper] **[ICML 2024, arXiv:2401]** [Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models](https://arxiv.org/abs/2401.06102)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Uses the LLM itself to decode its own hidden representations in natural language by patching activations into an inspection prompt.
- ![Paper][paper] **[ICLR 2024, arXiv:2310]** [Language Models Represent Space and Time](https://arxiv.org/abs/2310.02207)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Uses linear probes to show that LLMs learn coherent, linear internal world models of geographic coordinates and historical timelines.
- ![Preprint][preprint] **[arXiv:2310]** [Representation Engineering: A Top-Down Approach to AI Transparency (RepE)](https://arxiv.org/abs/2310.01405)
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Introduces a top-down transparency framework centered on population-level representations to read and control high-level cognitive states.
- ![Preprint][preprint] **[arXiv:2303]** [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112)
  - `Regime: Read-Only`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Trains lightweight affine translators per layer to decode intermediate residual states into vocabulary distributions more faithfully than the Logit Lens.

---

## 🎛 Part II: Training-Free / Inference-Time Intervention
*Steering behavior through forward-pass edits or representation-guided context selection without updating target-model weights. Context-mediated methods are identified explicitly.*

### 2.1 Global Activation Steering & Feature Clamping
- ![Preprint][preprint] **[arXiv:2612]** [Delta Steering: Can RLVR Math Reasoning Transfer Across Models?](https://arxiv.org/abs/2612.29747)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses leading output directions of RLVR weight differences as post-block steering vectors in another model, finding a 2.25-point MATH500 gain that is statistically inconclusive on 400 held-out problems.
- ![Preprint][preprint] **[arXiv:2612]** [Difficulty-Aware Inference-Time Steering for Large Language Models](https://arxiv.org/abs/2612.27847)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Ranks labeled examples by model-relative in-context PVI, constructs contrastive activation vectors from difficult subsets, and applies them at inference without backbone updates; difficulty selects the construction data rather than proving a per-query difficulty gate.
- ![Preprint][preprint] **[arXiv:2612]** [How Synthetic Sounds Steer Chain-of-Thought in Large Audio-Language Models](https://arxiv.org/abs/2612.25904)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: Audio-Language`
  - *TL;DR:* Links non-speech-audio effects on explicit reasoning to a text-CoT direction at the final prompt state; activation interventions test the pathway, and a gradient-free sound search uses hidden-state projections rather than generated-answer scores.
- ![Blog][blog] **[OpenAI, 2026-12-15]** [Possible unverbalized collusion in confession monitors](https://openai.com/safety-alignment/misalignment-reports/possible-unverbalized-collusion-in-confession-monitors/)
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Activations`
  - *TL;DR:* Uses Oracle Lens descriptions to form a self-protection hypothesis about prompted confession monitors, then amplifies or weakens an activation direction to test severity-score changes; the evidence is preliminary and does not establish deliberate concealment.
- ![Preprint][preprint] **[arXiv:2612]** [One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering](https://arxiv.org/abs/2612.20485) ([Code](https://github.com/ShuheWang1998/oneconcept_threevectors))
  - `Regime: Read-Only / Training-Free`; `Target: Direction / SAE-Feature`; `Site: Residual`
  - *TL;DR:* Compares MCQ, lexical-list, and event-structural contrasts for the same concept pairs; steering tests, SAE analyses, and counterfactual completions show that contrast format adds distinct relational, lexical, or answer-label components to the vector.
- ![Preprint][preprint] **[arXiv:2612]** [Activation Steering and the Dynamics of Language Model Sampling](https://arxiv.org/abs/2612.15310) ([Code](https://github.com/MagamedT/steering-dynamics))
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Models steered token-frequency dynamics with an ODE for a one-layer transformer without positional encoding, deriving finite-time approximation bounds and strength-dependent equilibria that explain limiting sampling collapse in this setting.
- ![Preprint][preprint] **[arXiv:2612]** [Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects](https://arxiv.org/abs/2612.14333) ([Code](https://github.com/mubtasimahasan/emotion-activation-steering))
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Extracts emotion directions from native stories in six languages and tests cross-lingual residual steering, separating shared geometry, low-resource directional coherence, and side effects; refusal preservation uses an added refusal component.
- ![Preprint][preprint] **[arXiv:2612]** [Activation Steering Is a Data Problem](https://arxiv.org/abs/2612.08429)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Compares extraction data and algorithms across 144 behaviors and three models, finding that demonstrated behaviors yield stronger activation-steering vectors than instructions under capability-preservation constraints.
- ![Preprint][preprint] **[arXiv:2611]** [SteeringFrames: Innocuous Changes that Steer Multimodal Language Models](https://arxiv.org/abs/2611.40293)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: Multimodal`
  - *TL;DR:* Investigates representation-space steering attacks in multimodal language models, showing how subtle input perturbations hijack behavior along specific hidden-state directions.
- ![Blog][blog] **[Anthropic, 2026-11-23]** [Returning to the Neuron Basis for Interpretability, Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/)
  - `Regime: Training-Free`; `Target: Neuron`; `Site: MLP`
  - *TL;DR:* Applies neuron-basis interpretability to practical safety and steering tasks via targeted inference-time MLP neuron interventions.
- ![Paper][paper] **[NeurIPS 2026, arXiv:2611]** [Few-Shot Visual Concept Extraction for Steering Diffusion Transformers](https://arxiv.org/abs/2611.19440)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Extracts global style and local object concept directions from DiT block updates using masked difference-of-means with just five contrastive prompt pairs.
- ![Preprint][preprint] **[arXiv:2611]** [Breaking Bad: "Going Badly" Activations Drive Reward Hacking](https://arxiv.org/abs/2611.14996)
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Extracts a task-badness direction from everyday stories without hacking examples, tracks its rise during repeated failures, and finds that moderate subtraction reduces hacking in Qwen while excessive suppression impairs recognition of failed tests.
- ![Paper][paper] **[AACL-IJCNLP 2026, arXiv:2611]** [Information-Theoretic Design of Sparse Autoencoder-Based Steering](https://arxiv.org/abs/2611.01378) ([Proceedings](https://aclanthology.org/2026.aacl-long.258/))
  - `Regime: Training-Free`; `Target: SAE-Feature / Direction`; `Site: Residual`
  - *TL;DR:* Uses Jensen–Shannon divergence between empirical SAE firing distributions to design residual steering vectors from analytic virtual-shift responses, with a general-language distribution cost and pulse tests of downstream effects.
- ![Paper][paper] **[NeurIPS 2026 Poster, arXiv:2606]** [Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control](https://arxiv.org/abs/2606.04775) ([Poster](https://neurips.cc/virtual/2026/poster/150198), [Code](https://github.com/trustworthyrobotics/la-lqr))
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Formulates video DiT denoising as a finite-horizon dynamical system, using JVP/VJP-estimated linear dynamics and LQR optimal control to compute minimally invasive layer- and timestep-wise safety steering signals.
- ![Paper][paper] **[NeurIPS 2026, arXiv:2605]** [HyperTransport: Amortized Conditioning of T2I Generative Models](https://arxiv.org/abs/2605.08254) ([Apple](https://machinelearning.apple.com/research/hypertransport-amortized-conditioning))
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Activations`; `Modality: DiT / Multimodal`
  - *TL;DR:* Trains an optimal-transport hypernetwork to map CLIP concept embeddings to activation-intervention parameters for frozen image generators, amortizing per-concept fitting and enabling continuous, cross-modal concept control.
- ![Paper][paper] **[ICML 2026, arXiv:2605]** [Steer Like the LLM: Activation Steering that Mimics Prompting (PSR)](https://arxiv.org/abs/2605.03907) ([Proceedings](https://proceedings.mlr.press/v306/heyman26a.html))
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Designs activation steering vectors that mimic the internal representational shifts of prompting, outperforming prior steering baselines with high coherence.
- ![Preprint][preprint] **[arXiv:2603]** [Steering Video Diffusion Transformers with Massive Activations (STAS)](https://arxiv.org/abs/2603.17825)
  - `Regime: Training-Free`; `Target: Neuron`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Exploits massive activations in video DiTs (including Wan and CogVideoX) for zero-overhead inference-time steering to improve generation quality and temporal consistency.
- ![Preprint][preprint] **[arXiv:2602]** [TADA! Tuning Audio Diffusion Models through Activation Steering](https://arxiv.org/abs/2602.11910)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: DiT`
  - *TL;DR:* Extends training-free activation steering to audio diffusion models—including Diffusion Transformers such as Stable Audio Open—for controllable acoustic generation without weight updates.
- ![Paper][paper] **[NeurIPS 2024, arXiv:2406]** [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
  - `Regime: Training-Free / Param-Level`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Demonstrates that refusal across diverse open-weight LLMs is mediated by a single residual-stream direction that can be ablated or injected.
- ![Paper][paper] **[ACL 2024, arXiv:2312]** [Steering Llama 2 via Contrastive Activation Addition (CAA)](https://arxiv.org/abs/2312.06681)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Computes steering vectors from contrastive prompt pairs and adds them to the residual stream at inference time to control alignment-relevant behaviors.
- ![Preprint][preprint] **[arXiv:2308]** [Steering Language Models With Activation Engineering (ActAdd)](https://arxiv.org/abs/2308.10248)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses single-pair activation differences on contrastive prompts to shift generation style, sentiment, and topic without fine-tuning.
- ![Paper][paper] **[NeurIPS 2023, arXiv:2306]** [Inference-Time Intervention: Eliciting Truthful Answers from a Language Model (ITI)](https://arxiv.org/abs/2306.03341)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Attn`
  - *TL;DR:* Identifies attention heads with high linear probing accuracy for truthfulness and shifts their activations along truth-correlated directions during inference.

### 2.2 Selective & Conditional Intervention
- ![Preprint][preprint] **[arXiv:2612]** [OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos](https://arxiv.org/abs/2612.30684)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Attn`; `Modality: Omni`
  - *TL;DR:* Uses attention saliency to reclaim low-priority audio KV slots and revisit selected video spans at higher frame density, testing the contribution of token ranking against matched random eviction and uniform refilling.
- ![Preprint][preprint] **[arXiv:2612]** [R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs](https://arxiv.org/abs/2612.30211)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Activations`; `Modality: VLA`
  - *TL;DR:* Builds a bank of repair operators from supervised shifts in failed driving representations, then trains a preview model and router to choose a feature edit while keeping the VLM and action head frozen.
- ![Preprint][preprint] **[arXiv:2612]** [Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models](https://arxiv.org/abs/2612.30129) ([Code](https://github.com/FatShion-FTD/Depth-Is-a-Privacy-Surface))
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Audits privacy across recurrent depths and uses a first-step hidden-state classifier to route flagged Ouro prompts to full depth, reducing refusals lost to early exit without forcing a refusal.
- ![Preprint][preprint] **[arXiv:2612]** [EviScale: Dynamic Visual Refocusing for Test-Time Scaling in Multimodal Reasoning](https://arxiv.org/abs/2612.30102)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Activations`; `Modality: Vision-Language`
  - *TL;DR:* Matches decoder-input embeddings from each reasoning chunk to projected image tokens, using coverage gains to choose which visual evidence to reinsert and how many tokens to spend.
- ![Preprint][preprint] **[arXiv:2612]** [OERG: Odd-Even Response Geometry for Efficient Test-Time Adversarial Defense of VLMs](https://arxiv.org/abs/2612.28616)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Activations`; `Modality: Vision-Language`
  - *TL;DR:* Probes frozen visual-encoder features with symmetric image perturbations, detects odd–even response imbalance and uses an even-energy gradient for one-step input restoration; prediction refinement changes test-time inputs and scores, not model weights.
- ![Preprint][preprint] **[arXiv:2612]** [Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2612.27517)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Attn / Residual`; `Modality: Vision-Language`
  - *TL;DR:* Uses positional-encoding and attention-flow interventions to isolate background-sensitive spatial heads, then preserves full visual KV for their native KV groups while compressing the remaining groups; tests spatial and general VLM benchmarks.
- ![Preprint][preprint] **[arXiv:2612]** [Reliable Activation Steering under Sampling](https://arxiv.org/abs/2612.27282)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses response-sampled RL to learn a steering direction and activation-conditioned tokenwise strength controller, with benign-distribution retention; evaluates the probability that all repeated responses succeed while keeping target-model weights frozen.
- ![Preprint][preprint] **[arXiv:2612]** [Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167) ([Code](https://github.com/crabshellman/Social-Representations-ORepE))
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Extracts trait directions from gradients of entity-specific yes/no judgments and clamps them only at the selected entity’s name tokens during prefill; tests partner choice, code-auditor favoritism and tacit pricing collusion without backbone updates.
- ![Preprint][preprint] **[arXiv:2612]** [Recovering Tool Caches from Mutable Contexts via Projection Steering](https://arxiv.org/abs/2612.25827)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Recontextualizes cached tool-response residual states by removing and adding prefix-related projection components, then rebuilds KV and recurrent states with selective recomputation; targets reuse after context compaction without weight updates.
- ![Preprint][preprint] **[arXiv:2612]** [A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions](https://arxiv.org/abs/2612.24054)
  - `Regime: Training-Free`; `Target: Subspace / Direction`; `Site: Residual`
  - *TL;DR:* Expresses a source state in a country-name dictionary of J-lens directions and replaces recipient coefficients using its own dictionary, without fitting a cross-model map; transfers named entities in two-hop tasks, but finds no arithmetic or distillation advantage.
- ![Preprint][preprint] **[arXiv:2612]** [Beyond Voting: Learning Internal Correction from Answer Competition](https://arxiv.org/abs/2612.23653)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Averages target-over-competitor likelihood gradients at prompt-final residual states into fixed task directions; a five-layer prefill-only edit is inherited through the KV cache by sampled continuations, without backbone updates or decoding-step intervention.
- ![Preprint][preprint] **[arXiv:2612]** [Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya](https://arxiv.org/abs/2612.22788) ([Code](https://github.com/DivyamGupta12/recognition_without_refusal))
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses residual-state probes to gate multilingual safety repair in Tiny Aya: flagged requests try an English refusal route, with refusal-direction steering as fallback; the backbone stays frozen and benign failures are measured separately.
- ![Preprint][preprint] **[arXiv:2612]** [Sparse-Probe Activation Steering for Capability-Preserving Sycophancy Mitigation in LLMs](https://arxiv.org/abs/2612.21710)
  - `Regime: Training-Free`; `Target: Neuron / Direction`; `Site: Attn / MLP`
  - *TL;DR:* Fits a hard-sparse probe to paired sycophantic and non-sycophantic trajectories, selects native attention or MLP coordinates across layers, and steers those coordinates during generation to improve the measured truthfulness-capability tradeoff.
- ![Preprint][preprint] **[arXiv:2612]** [InVEST: Steering from Internal Visual Evidence to Mitigate Hallucinations in Large Vision-Language Models](https://arxiv.org/abs/2612.20913) ([Code](https://github.com/alexzdy/InVEST))
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual`; `Modality: Vision-Language`
  - *TL;DR:* Builds a sample-specific visual-evidence span from the mandatory multimodal prefill, then applies bounded minimum-norm residual repairs only when prompt-calibrated support deteriorates; the frozen LVLM needs no extra multimodal forward pass.
- ![Preprint][preprint] **[arXiv:2612]** [Matched Activations, Matched Scores, Different Clamp Effects](https://arxiv.org/abs/2612.19679)
  - `Regime: Read-Only / Training-Free`; `Target: Neuron / Direction`; `Site: Embeddings / MLP`
  - *TL;DR:* Shows that matching a neuron activation and an answer score with continuous prompt edits can hide different clamp effects; a predictor-corrector optimizer adds causal-fidelity constraints, while scalar agreement still need not preserve the next-token distribution.
- ![Preprint][preprint] **[arXiv:2612]** [Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2](https://arxiv.org/abs/2612.18975)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`; `Modality: Video / World Model`
  - *TL;DR:* Contrasts closed-ring direction with open-curve speed and acceleration representations in frozen V-JEPA 2; spline-based residual edits survive downstream processing and redirect latent forecasts better than linear edits on controlled single-disk videos.
- ![Preprint][preprint] **[arXiv:2612]** [Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models](https://arxiv.org/abs/2612.18672)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Finds refusal can remain linearly readable while coherent refusal fails beyond trained loop depth; SafeLoop anchors each input’s shallow refusal coordinate at recurrent boundaries, with gains bounded by degeneration and over-refusal.
- ![Preprint][preprint] **[arXiv:2612]** [When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers](https://arxiv.org/abs/2612.18568) ([Code](https://github.com/Mr-DarkTesla/CircuitUnbreakers-arxiv))
  - `Regime: Training-Free`; `Target: Direction`; `Site: Activations`
  - *TL;DR:* Uses gated activation clipping to separate the decision to intervene from the clipping target in circuit-breaker models, exposing cases where harmful compliance rises despite largely retained task accuracy; evaluates safeguard robustness separately from capability.
- ![Preprint][preprint] **[arXiv:2612]** [Don't Disconnect, Just Redirect: Rotation-Based Residual Steering for Multi-Instance Image Editing](https://arxiv.org/abs/2612.18495)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: DiT / Vision`
  - *TL;DR:* RoSIE rotates image-token residual-update deviations using reference, instruction, and neighboring-instance anchors, preserving deviation magnitudes while controlling local edits in a single forward pass; attention interactions remain available.
- ![Preprint][preprint] **[arXiv:2612]** [Language Models Monitor but Avoid Epistemic Uncertainty Mediated by Instruction](https://arxiv.org/abs/2612.18362) ([Code](https://github.com/JianningChen22/LLM_exploration_uncertainty))
  - `Regime: Read-Only / Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Probes action-value and epistemic-uncertainty directions during bandit decisions, then increases uncertainty-related activations or decreases chosen-value activations to test changes in exploration; establishes a controlled inference-time effect, not policy training.
- ![Preprint][preprint] **[arXiv:2612]** [ECS: Error-Clustered Steering for Post-Training Correction of Language Models](https://arxiv.org/abs/2612.17915)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Clusters residual errors in a PEFT-adapted model’s pooled hidden states, constructs cluster-specific correction directions, and softly routes a sequence-level activation displacement at inference; the adapted backbone stays frozen.
- ![Preprint][preprint] **[arXiv:2612]** [Opening the Black-Box Operator: Mechanistic Interpretability for LLM-Driven Algorithm Design](https://arxiv.org/abs/2612.16837)
  - `Regime: Read-Only / Training-Free`; `Target: SAE-Feature / Direction`; `Site: Residual`
  - *TL;DR:* Probes residual states for generated-heuristic failures and steers algorithm generation with SAE and contrastive directions; exploration/exploitation effects depend on task and dose, and exploitation can worsen the outer search.
- ![Preprint][preprint] **[arXiv:2612]** [Thinking is Talking: Looped Transformers Natively Support Latent Communication](https://arxiv.org/abs/2612.16395)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Transfers recurrent hidden states directly between instances sharing a frozen looped-model checkpoint, testing cross-depth compatibility and reasoning/token tradeoffs without training communication adapters; compatibility depends on the recurrence interface.
- ![Preprint][preprint] **[arXiv:2612]** [Harness/Model Co-Design at the Architectural Level via Programmable Latent Context](https://arxiv.org/abs/2612.15697)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual / Attn / Activations`
  - *TL;DR:* Trains auxiliary encoders or latent context values that write input embeddings, selected residuals, or layerwise keys and values into a frozen reader, evaluating retrieval, corpus/trajectory compression, and subagent synthesis.
- ![Preprint][preprint] **[arXiv:2612]** [Steering by Osmosis: LLM Behavior Can Be Implicitly Steered Through Context](https://arxiv.org/abs/2612.14954)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Greedily selects in-context examples using their joint activation shift along a persona vector; selected contexts steer frozen models through ordinary prompting, without writing activations or updating weights.
- ![Preprint][preprint] **[arXiv:2612]** [Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back](https://arxiv.org/abs/2612.14234) ([Project](https://vanlinlin.github.io/instruction-writeback/))
  - `Regime: Read-Only / Training-Free`; `Target: Direction / Subspace`; `Site: Attn`; `Modality: Multimodal / VLA`
  - *TL;DR:* Recomputes instruction-versus-neutral differences in image keys and values at each policy call and writes them back at fixed norm, strengthening language control in instruction-infused frozen VLA policies with measurable standard-task costs.
- ![Preprint][preprint] **[arXiv:2612]** [PartKey: Unlocking Part-Level 3D Generation in Structured-Latent Models via Attention Probing](https://arxiv.org/abs/2612.13905)
  - `Regime: Read-Only / Training-Free`; `Target: Subspace`; `Site: Attn / Activations`; `Modality: Multimodal`
  - *TL;DR:* Reads cross-attention and decoder features with small part probes trained on procedural primitives, then completes 3D parts using reference key/value sharing in a frozen generator without 3D part annotations.
- ![Preprint][preprint] **[arXiv:2612]** [Where, When, and How to Steer Diffusion Language Models](https://arxiv.org/abs/2612.11158)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Learns hidden-state-dependent steering strengths by masked denoising on frozen diffusion language models, jointly comparing token regions, denoising schedules, and intervention magnitude under one protocol.
- ![Preprint][preprint] **[arXiv:2612]** [Modality-Decoupled Activation Steering for Hallucination Reduction in Audio-Visual Large Language Models](https://arxiv.org/abs/2612.10491)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`; `Modality: Omni / Multimodal`
  - *TL;DR:* Builds audio- and visual-specific contrastive activation pairs from sampled-response consistency, then injects separate directions with layer-specific strengths and optional hidden-state-based modality weighting in Qwen2.5-Omni-3B.
- ![Preprint][preprint] **[arXiv:2612]** [A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes](https://arxiv.org/abs/2612.02867)
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`
  - *TL;DR:* Fits thinking-versus-non-thinking residual differences with token-associated Jacobian-lens directions and writes them during an early decoding window, inducing longer reasoning traces with model- and budget-dependent accuracy gains.
- ![Preprint][preprint] **[arXiv:2612]** [Steering Policies with Emergent Registers (RegiSteer)](https://arxiv.org/abs/2612.01958) ([Project](https://three-bee.github.io/registeer_website/))
  - `Regime: Training-Free`; `Target: Direction / Subspace`; `Site: Residual`; `Modality: Multimodal / VLA`
  - *TL;DR:* Identifies action-attended visual register tokens and optimizes test-time residuals on them to steer frozen vision-language-action policies toward Cartesian targets and spatial constraints without weight updates.
- ![Blog][blog] **[Hedra, 2026-11-18]** [mINT: The First Mechanistic Interpretability Framework for World Models](https://www.hedra.com/blog/mechanistic-interpretability-framework-world-models)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Attn / Residual`; `Modality: Multimodal`
  - *TL;DR:* Localizes motion-control heads in frozen MiniMax H3 using block and randomized-subset interventions, then adjusts prompt-attention floors and head outputs during early denoising; an agent skill packages the causal search procedure.
- ![Preprint][preprint] **[arXiv:2611]** [Right Token, Right Time: From Per-Token Gating to Trajectory-Aware Activation Steering](https://arxiv.org/abs/2611.18274)
  - `Regime: Training-Free`; `Target: SAE-Feature / Direction`; `Site: Residual`
  - *TL;DR:* Allocates a fixed token-intervention budget using instantaneous feature alignment (CFP) or trajectory-aware PI feedback (CLABS), comparing behavioral control and fluency at matched budgets on two open base models.
- ![Preprint][preprint] **[arXiv:2611]** [J-Anchor: Defending Against Prefill Attacks via J-Space Selective Refusal Restoration](https://arxiv.org/abs/2611.01342)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Performs selective, training-free refusal restoration in J-space using pre-attack signals as an anchor to defend against prefill attacks while preserving utility.
- ![Preprint][preprint] **[arXiv:2609]** [When Does the Concept of "Dog" Emerge in an Audio LLM?](https://arxiv.org/abs/2609.33458)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`; `Modality: Omni`
  - *TL;DR:* Reads a dog-related direction with the Jacobian lens in Qwen2.5-Omni-7B and tests it at the pre-generation decision position, finding stronger effects on species judgments than on the animal-versus-other task.
- ![Preprint][preprint] **[arXiv:2609]** [GAPS: Dimension-Level Gates for Conditional Activation Steering](https://arxiv.org/abs/2609.01878)
  - `Regime: Training-Free`; `Target: Neuron / Direction`; `Site: Residual`
  - *TL;DR:* Adds a second axis of selectivity to conditional steering—dynamically gating which individual hidden dimensions to steer rather than only when to steer—strictly improving the safety-utility Pareto frontier.
- ![Paper][paper] **[EMNLP 2026, arXiv:2608]** [ALTSTEER: Selective Safety Steering for Moving Beyond Hard Refusals to Constructive Alternatives](https://arxiv.org/abs/2608.30197)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Uses a parameter-free, layer-aggregated refusal alignment signal to trigger selective steering, then shifts the trajectory from refusal-anchored control toward orthogonalized constructive safe completions.
- ![Paper][paper] **[NeurIPS 2026, arXiv:2602]** [Mitigating Memorization Where It Happens (GSS)](https://arxiv.org/abs/2602.08901) ([Code](https://github.com/ubc-tea/Mitigating-Memorization-Where-It-Happens))
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Introduces Gated Subspace Steering (GSS), a training-free inference-time intervention that derives closed-form probe-steer pairs via whitened SVD and uses a threshold gate to selectively suppress verbatim memorization only at high-signal token positions.
- ![Blog][blog] **[Anthropic, 2026-01-19]** [The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models](https://www.anthropic.com/research/assistant-axis) ([arXiv:2601](https://arxiv.org/abs/2601.10387))
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Identifies a primary "Assistant Axis" in persona space and introduces activation capping to prevent harmful persona drift during long conversations.
- ![Paper][paper] **[ICLR 2026, arXiv:2506]** [AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint](https://arxiv.org/abs/2506.07022)
  - `Regime: Training-Free`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Learns an input-dependent refusal steering matrix constrained to the null space of benign prompt activations, inducing refusal on jailbreaks while leaving benign hidden states nearly untouched.
- ![Preprint][preprint] **[arXiv:2504]** [AdaSteer: Your Aligned LLM is Inherently an Adaptive Jailbreak Defender](https://arxiv.org/abs/2504.09466)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Performs dual-direction adaptive steering along both Rejection and Harmfulness directions with input-dependent coefficients, defending against jailbreaks while minimizing false refusals on benign queries.
- ![Paper][paper] **[ICLR 2025, arXiv:2409]** [Programming Refusal with Conditional Activation Steering (CAST)](https://arxiv.org/abs/2409.05907)
  - `Regime: Training-Free`; `Target: Direction`; `Site: Residual`
  - *TL;DR:* Dynamically checks whether a prompt's hidden state matches a condition vector before applying refusal steering, enabling fine-grained rules without fine-tuning.

---

## 🔧 Part III: Representation-Guided Parameter-Level Intervention
*Using hidden-state geometry, causal tracing, or activation signals to guide persistent weight updates, RL credit assignment, data selection, and localized neuron editing.*

### 3.1 Closed-Form Editing & Weight Orthogonalization
- ![Preprint][preprint] **[arXiv:2612]** [GRASP: Target-Aware Nullspace Selection via Generalized Rayleigh Quotients For Concept Erasure](https://arxiv.org/abs/2612.30560)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: DiT / Vision`
  - *TL;DR:* Selects edit directions by a generalized eigenproblem over target and retained text features, then modifies text-conditioning projections in Stable Diffusion and FLUX.1-schnell to balance erasure and preservation.
- ![Preprint][preprint] **[arXiv:2612]** [Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning](https://arxiv.org/abs/2612.25035)
  - `Regime: Param-Level`; `Target: Subspace / Direction`; `Site: MLP / Weights`; `Modality: Vision-Language`
  - *TL;DR:* Edits vision-encoder MLP weights to erase text-defined concept directions with a linearized least-squares step, then equalizes concept-class mean features with closed-form output-matrix edits; the language model stays unchanged, but encoder parameters are permanently modified.
- ![Preprint][preprint] **[arXiv:2612]** [LoCUS: Causally Localizing Concepts in the Weights of Vision Encoders](https://arxiv.org/abs/2612.22145) ([Author page](https://frangente.dev/publications#paper-locus))
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Weights`; `Modality: Vision`
  - *TL;DR:* Learns sparse low-rank components of existing vision-encoder weights from unpaired concept-positive and concept-negative images; subtracting the components suppresses the concept while preserving unrelated representations, with recovery checks on toy and injected circuits.
- ![Preprint][preprint] **[arXiv:2612]** [Sparbliteration: Compute-Efficient Refusal Removal Through Sparse Column Editing](https://arxiv.org/abs/2612.10050) ([Code](https://github.com/microsoft/Sparbliterate), [Microsoft research blog, Dec 14](https://www.microsoft.com/en-us/research/blog/small-model-edits-can-remove-ai-refusal-behavior-but-a-training-based-defense-persists/))
  - `Regime: Param-Level`; `Target: Direction / Neuron`; `Site: Weights`
  - *TL;DR:* Measures refusal-associated activation directions and makes closed-form edits to selected residual-writer columns, choosing candidates with development utility checks; the companion Microsoft study tests an agent-found edit and a defense that survives refusal removal.
- ![Paper][paper] **[ICLR 2025 Oral, arXiv:2410]** [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Projects weight perturbations onto the null space of preserved knowledge representations before updating MLP weights, preventing catastrophic forgetting.
- ![Paper][paper] **[NeurIPS 2024, arXiv:2405]** [WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models](https://arxiv.org/abs/2405.14768)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Introduces a dual-parametric memory scheme with activation-guided routing to enable lifelong sequential model editing without capability collapse.
- ![Paper][paper] **[AAAI 2024, arXiv:2308]** [PMET: Precise Model Editing in a Transformer](https://arxiv.org/abs/2308.08742)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Attn / Weights`
  - *TL;DR:* Refines MEMIT by simultaneously optimizing hidden states of both attention and FFN components while updating only FFN weights for more precise editing.
- ![Paper][paper] **[ICLR 2023, arXiv:2210]** [Mass-Editing Memory in a Transformer (MEMIT)](https://arxiv.org/abs/2210.07229)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Extends ROME to update thousands of factual associations simultaneously by distributing closed-form weight updates across multiple critical MLP layers.
- ![Paper][paper] **[NeurIPS 2022, arXiv:2202]** [Locating and Editing Factual Associations in GPT (ROME)](https://arxiv.org/abs/2202.05262)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Uses causal tracing on hidden states to locate factual recall in mid-layer MLPs, then applies a closed-form rank-one weight update.

### 3.2 Representation-Guided Fine-Tuning, RL & Unlearning
- ![Preprint][preprint] **[arXiv:2612]** [Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining](https://arxiv.org/abs/2612.31016) ([Code](https://github.com/BellXP/HadaSmooth))
  - `Regime: Param-Level`; `Target: Direction / Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Traces large residual outliers to feedback through the language-model head during orthogonalized pretraining and tests HadaSmooth, a fixed rotation before the head that can be folded into its weights for deployment.
- ![Preprint][preprint] **[arXiv:2612]** [Geometric Decomposition of Reasoning Logic in Latent Spaces](https://arxiv.org/abs/2612.28819) ([Code](https://github.com/Newiz430/Geometric-Decomposition))
  - `Regime: Param-Level`; `Target: Subspace / Direction`; `Site: Residual / Weights`
  - *TL;DR:* Decomposes teacher and latent reasoning trajectories with compact SVD and adds a spectral-mass matching objective to latent SFT; aligns a principal direction and expands orthogonal variation to counter trajectory collapse, rather than performing inference-only steering.
- ![Preprint][preprint] **[arXiv:2612]** [Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech](https://arxiv.org/abs/2612.27098)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual / Weights`; `Modality: Audio / Vision / Language`
  - *TL;DR:* Trains low-rank layerwise bridges that exchange continuous hidden states between frozen language and specialist models; full-duplex speech uses shared weights with separate causal histories, so the LLM stays frozen while bridge and speech parameters learn.
- ![Preprint][preprint] **[arXiv:2612]** [Knowing Is Not Acting: When Better Representations Fail to Improve Robot Control](https://arxiv.org/abs/2612.26909)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: Vision-Language-Action`
  - *TL;DR:* Audits representation-aligned robot-policy training with paired closed-loop rollouts: improved arm-state probes can accompany lower perturbed-start success, while pooled query-token supervision partly repairs dense-matching failures in deployment-dependent ways.
- ![Preprint][preprint] **[arXiv:2612]** [Controlling Feature Reliance in Radiology Foundation Models through Representation Shaping](https://arxiv.org/abs/2612.26318) ([Research blog, Dec 18](https://www.goodfire.com/research/concept-invariance-radiology))
  - `Regime: Param-Level`; `Target: Direction / Subspace`; `Site: Activations / Weights`; `Modality: Vision-Language`
  - *TL;DR:* Estimates confound directions and penalizes prediction changes under counterfactual activation projection; updates diagnostic heads or generative-model parameters to reduce shortcut reliance while retaining the encoded concept for other uses.
- ![Preprint][preprint] **[arXiv:2612]** [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/abs/2612.26220) ([Code](https://github.com/zz1358m/Q-Latent-Reasoning))
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`
  - *TL;DR:* Inserts learned position-specific vector quantizers into CODI and Coconut during matched training; collapsed checkpoints retain accuracy and can prefill constant latent states instead of recurrent rollout, without implying that unmodified latent models ignore their states.
- ![Blog][blog] **[MBZUAI / LessWrong, 2026-12-15]** [Stress-testing activation-based interventions against reward hacking in RL](https://www.lesswrong.com/posts/28KDewZZAF6eZbkRL/stress-testing-activation-based-interventions-against-reward) ([Runs](https://huggingface.co/yelarys/rh-interventions), [Code](https://github.com/Yelar/rh-interventions))
  - `Regime: Param-Level`; `Target: Direction`; `Site: Residual / Weights`
  - *TL;DR:* Removes a residual direction during Qwen3-4B LoRA training with GRPO and retests without the intervention, finding cheating in three of ten main coding runs and no clear advantage over random-direction controls.
- ![Preprint][preprint] **[arXiv:2612]** [Reasoning Geometry Guides Agentic Reinforcement Learning](https://arxiv.org/abs/2612.24136)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Measures intrinsic dimension and information volume of final-layer reasoning-token states before tool calls, then modulates turn-level GRPO advantages while retaining external task returns; tests score assignment and geometric components in multi-turn agents.
- ![Preprint][preprint] **[arXiv:2612]** [An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in RL](https://arxiv.org/abs/2612.23605)
  - `Regime: Param-Level`; `Target: Direction / Subspace`; `Site: Residual / MLP / Weights`
  - *TL;DR:* Compares frozen activation probes used as penalties during GRPO-style policy updates in MBPP honeypots; target-policy rollout data is more reliable than off-domain text, while structural probes do not suppress hacking more often than linear probes.
- ![Preprint][preprint] **[arXiv:2612]** [SAEVoting: Auditable Feature-Level Cross-Lingual Safety Alignment via Sparse Autoencoders](https://arxiv.org/abs/2612.21562)
  - `Regime: Param-Level`; `Target: SAE-Feature`; `Site: Residual / Weights`
  - *TL;DR:* Intersects active SAE features across parallel reference-language prompts and aligns target-language reconstructions to that consensus in a separate post-SFT/DPO stage; frozen SAE gradients update the LLM with a dominant-language retention anchor.
- ![Preprint][preprint] **[arXiv:2612]** [Probe-Guided Reinforcement Learning for Vision-Language Models](https://arxiv.org/abs/2612.20130) ([Project](https://vishnusathwikreddy.github.io/SPIRO/), [Code](https://github.com/vishnusathwikreddy/SPIRO))
  - `Regime: Param-Level`; `Target: Direction / Subspace`; `Site: Activations / Weights`; `Modality: Vision-Language`
  - *TL;DR:* Trains three calibrated span probes on frozen VLM hidden states using offline judge and object labels; a frozen reward copy scores new rollouts for length-matched GRPO policy updates, reducing visually unsupported claims without online external judging.
- ![Preprint][preprint] **[arXiv:2612]** [Towards Traceable Reasoning for MLLM-based Segmentation via Sparse Circuit Attribution](https://arxiv.org/abs/2612.19760)
  - `Regime: Param-Level`; `Target: SAE-Feature / Subspace`; `Site: Activations / Weights`; `Modality: Vision-Language / Segmentation`
  - *TL;DR:* Discovers task-aware SAE-feature circuits with activation gradients and attention attribution, then uses a circuit-tracing score as a GRPO reward alongside segmentation losses to connect multimodal reasoning with reference-token grounding.
- ![Preprint][preprint] **[arXiv:2612]** [Flow Model Post-Training as Representation Distribution Matching](https://arxiv.org/abs/2612.16508) ([Project](https://alan-lanfeng.github.io/FlowRDM-website/), [Code](https://github.com/vita-epfl/FlowRDM))
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: DiT / Multimodal`
  - *TL;DR:* Uses intermediate generator features to match samples to reward-weighted groups, pulls feature-space directions back to samples, and fits flow-model velocity updates; visual experiments explicitly read DiT hidden states.
- ![Preprint][preprint] **[arXiv:2612]** [MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing](https://arxiv.org/abs/2612.15402)
  - `Regime: Param-Level`; `Target: Subspace / SAE-Feature`; `Site: Residual / Weights`
  - *TL;DR:* Fits performance-gap probes on multilingual hidden states, then uses frozen probe scores and a KL anchor for LLM alignment, alternating with high-resource task fine-tuning to improve transfer without indiscriminate language matching.
- ![Preprint][preprint] **[arXiv:2612]** [Latent Depth Recursion Reveals Post-Training Dynamics in Multimodal LLMs](https://arxiv.org/abs/2612.11435)
  - `Regime: Read-Only / Param-Level`; `Target: Subspace`; `Site: Residual / Weights`; `Modality: Multimodal`
  - *TL;DR:* Analyzes residual-update alignment and shrinking layer-recursion headroom through multimodal post-training, then tests category-specific repeated-block GSPO; separate category models outperform a single shared-route configuration.
- ![Preprint][preprint] **[arXiv:2611]** [Proactive Monitoring and Mitigation of Reward Hacking in Recursively Improving AI via Representational Effective Theory](https://arxiv.org/abs/2611.37159) ([Code](https://github.com/ustaomeroglu/RET), [Project](https://ustaomeroglu.github.io/RET/reward-hacking.html))
  - `Regime: Read-Only / Training-Free / Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Learns low-dimensional macrostates and dynamics from hidden-state trajectories to detect reward hacking across training updates, suppress it through inference-time steering, and guide reinforcement learning through monitor-based reward shaping.
- ![Preprint][preprint] **[arXiv:2612]** [Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning](https://arxiv.org/abs/2612.30720)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: Vision-Language`
  - *TL;DR:* Estimates how perturbing each visual or text prefix embedding changes suffix loss, then targets high-scoring positions for unlearning while constraining prediction drift on the remaining prefix tokens.
- ![Preprint][preprint] **[arXiv:2611]** [Shaping & Monitoring Models through their Internal Representations](https://arxiv.org/abs/2611.07071) ([Code](https://github.com/goodfire-ai/reliance))
  - `Regime: Read-Only / Param-Level`; `Target: Direction / Subspace`; `Site: Residual / Weights`; `Modality: Vision`
  - *TL;DR:* Introduces Mechanistic Shaping to constrain concept expression and reliance during supervised and reinforcement learning, and analyzes whether targeted concepts remain monitorable under representational drift, erasure, and nonlinear re-encoding.
- ![Preprint][preprint] **[arXiv:2608]** [Automated Researchers Can Mitigate Well-characterized Alignment Failures](https://arxiv.org/abs/2608.28945) ([Code](https://github.com/YuehHanChen/automated_alignment_researcher))
  - `Regime: Param-Level`; `Target: Direction`; `Site: Residual / Weights`
  - *TL;DR:* Studies automated post-training research, including activation-steered teachers distilled into target-model weights; on the analyzed sycophancy axis, steering improves the self-distillation teacher, linking internal intervention to a measured training-search loop.
- ![Preprint][preprint] **[arXiv:2604]** [SHEAR: Hidden States Know Where Reasoning Diverges: Credit Assignment via Span-Level Wasserstein Distance](https://arxiv.org/abs/2604.23318)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Compares local hidden-state distributions between correct and incorrect rollouts via Wasserstein distance to reshape token-level GRPO advantages.
- ![Paper][paper] **[ACL 2026 Findings, arXiv:2604]** [REGLU: Representation-Guided Parameter-Efficient LLM Unlearning](https://arxiv.org/abs/2604.17396)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Uses internal representation signals to guide parameter-efficient unlearning, achieving strong forgetting on TOFU and WMDP while preserving utility.
- ![Preprint][preprint] **[arXiv:2602]** [Features as Rewards: Scalable Supervision for Open-Ended Tasks via Interpretability (RLFR)](https://arxiv.org/abs/2602.10067)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Uses probes over a frozen base model's hidden representations to detect candidate hallucinations and reward corrections or retractions during RL, with probe-guided Best-of-N intervention selection at inference.
- ![Blog][blog] **[Anthropic, 2025-08-01]** [Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://www.anthropic.com/research/persona-vectors) ([arXiv:2507](https://arxiv.org/abs/2507.21509))
  - `Regime: Training-Free / Param-Level`; `Target: Direction`; `Site: Residual / Weights`
  - *TL;DR:* Extracts automated persona directions to monitor trait drift, filter training data, and apply preventative steering during fine-tuning.
- ![Preprint][preprint] **[arXiv:2507]** [CAFT: Steering Out-of-Distribution Generalization with Concept Ablation Fine-Tuning](https://arxiv.org/abs/2507.16795)
  - `Regime: Param-Level`; `Target: Direction / SAE-Feature`; `Site: Residual / Weights`
  - *TL;DR:* Projects out undesired concept directions during fine-tuning to steer OOD generalization and mitigate emergent misalignment without changing training data.
- ![Paper][paper] **[NeurIPS 2025, arXiv:2502]** [LUNAR: LLM Unlearning via Neural Activation Redirection](https://arxiv.org/abs/2502.07218)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Redirects forget-set hidden activations toward the model's inherent ignorance manifold while restricting parameter updates to a single MLP down-projection matrix for fast, robust unlearning.
- ![Preprint][preprint] **[arXiv:2406]** [Improving Alignment and Robustness with Circuit Breakers (Representation Rerouting)](https://arxiv.org/abs/2406.04313)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Weights`
  - *TL;DR:* Optimizes model weights using a hidden-state loss that reroutes harmful representations away from normal generation manifolds to block jailbreaks.
- ![Paper][paper] **[NeurIPS 2024, arXiv:2404]** [ReFT: Representation Finetuning for Language Models](https://arxiv.org/abs/2404.03592)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Residual`
  - *TL;DR:* Bridges activation steering and PEFT by learning low-rank, task-specific interventions directly on frozen hidden representations rather than weights.
- ![Paper][paper] **[ICML 2024, arXiv:2403]** [The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning (RMU)](https://arxiv.org/abs/2403.03218)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Weights`
  - *TL;DR:* Introduces Representation Misdirection for Unlearning (RMU), fine-tuning weights to steer hazardous hidden states toward random directions.

### 3.3 Interpretability-Guided Data Selection
- ![Preprint][preprint] **[arXiv:2612]** [Behavior Gradient Fields: The Geometry and Steering of Inducing Datasets](https://arxiv.org/abs/2612.29203)
  - `Regime: Param-Level`; `Target: Direction / Subspace`; `Site: Residual / Weights`
  - *TL;DR:* Studies inducing-data geometry with two reweighting algorithms: A-DSM ranks preference pairs by alignment with response-activation behavior directions, while MG-DSM differentiates through training; subsequent LoRA preference updates test behavioral changes and side effects.
- ![Preprint][preprint] **[arXiv:2606]** [Anatomy of Post-Training: Using Interpretability to Characterize Data and Shape the Learning Signal](https://arxiv.org/abs/2606.12360) ([Blog](https://www.goodfire.com/research/predictive-data-debugging))
  - `Regime: Param-Level`; `Target: SAE-Feature / Direction`; `Site: Residual / Weights`
  - *TL;DR:* Uses model-internal concept analyses to predict which behaviors preference data will teach, trace those signals to examples, and reshape data or feature-level learning signals to reduce off-target post-training effects.
- ![Preprint][preprint] **[arXiv:2605]** [IRDS: Interpretable RLVR Data Selection via Verifier-Coupled Sparse Autoencoder Coverage](https://arxiv.org/abs/2605.28247)
  - `Regime: Param-Level`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Combines SAE feature coverage with verifier feedback to select challenging yet learnable training problems for RLVR at low cost.
- ![Paper][paper] **[ACL 2026, arXiv:2604]** [IGDS: From Insight to Action: A Novel Framework for Interpretability-Guided Data Selection in Large Language Models](https://aclanthology.org/2026.acl-long.283/) ([arXiv](https://arxiv.org/abs/2604.25167))
  - `Regime: Param-Level`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Uses SAEs to discover candidate task features, validates them causally via intervention, and selects SFT data activating those features.
- ![Preprint][preprint] **[arXiv:2602]** [Probe-Based Data Attribution: Discovering and Mitigating Undesirable Behaviors in LLM Post-Training](https://arxiv.org/abs/2602.11079) ([Blog](https://www.goodfire.com/research/probe-based-data-attribution))
  - `Regime: Param-Level`; `Target: Direction`; `Site: Residual / Weights`
  - *TL;DR:* Matches activation-difference vectors for behavioral changes and preference pairs to identify problematic training examples, then causally validates mitigation by editing the dataset and rerunning DPO.
- ![Preprint][preprint] **[arXiv:2502]** [Diversity-driven Data Selection for Language Model Tuning through Sparse Autoencoder](https://arxiv.org/abs/2502.14050)
  - `Regime: Param-Level`; `Target: SAE-Feature`; `Site: Residual`
  - *TL;DR:* Uses SAE feature activations as a scalable, interpretable measure of dataset diversity to select compact subsets for instruction fine-tuning.

### 3.4 Localized Neuron & Subspace Updating
- ![Preprint][preprint] **[arXiv:2612]** [ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914) ([Project](https://nju3dv-humanoidgroup.github.io/ASPIRE/))
  - `Regime: Param-Level`; `Target: Neuron / Subspace`; `Site: Activations / Weights`
  - *TL;DR:* Estimates how well other channels can reconstruct selected neurons on calibration inputs, compensates their outgoing weights with a Schur-complement update and repurposes the freed channels for conditional computations.
- ![Preprint][preprint] **[arXiv:2612]** [Conceptual Plasticity for Online Domain-Incremental Vision Learning](https://arxiv.org/abs/2612.28597)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: Vision`
  - *TL;DR:* Clusters language-embedded class attributes into concept groups and routes online examples to localized heads; CoR keeps the vision encoder frozen, while CoR++ adds group-conditioned low-rank tail updates to restrict adaptation and interference.
- ![Preprint][preprint] **[arXiv:2612]** [Extracting Task-Specific Submodels from Large Language Models at the Neuron Level](https://arxiv.org/abs/2612.24055)
  - `Regime: Param-Level`; `Target: Neuron`; `Site: MLP / Weights`
  - *TL;DR:* Ranks individual MLP channels with task-margin Fisher-diagonal saliency and iteratively materializes smaller standalone checkpoints using the retained parent weights; clean task retention does not guarantee behavioral isolation or predictable adversarial robustness.
- ![Blog][blog] **[Hedra, 2026-11-30]** [Hedra uses mechanistic interpretability for continual learning in robotics](https://www.hedra.com/blog/hedra-uses-mechanistic-interpretability-for-continual-learning-in-robotics)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Activations / Weights`; `Modality: Multimodal`
  - *TL;DR:* Regresses low-light activation shifts against action changes to select three Cosmos3 policy projections, then fine-tunes them toward well-lit activations without new action labels; reported recovery is from a selected simulation-task subset.
- ![Preprint][preprint] **[arXiv:2611]** [BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization](https://arxiv.org/abs/2611.24578) ([Code](https://github.com/beita6969/BaseRSI))
  - `Regime: Param-Level`; `Target: Neuron / Subspace`; `Site: MLP / Weights`; `Modality: Multimodal`
  - *TL;DR:* Recursively internalizes harness gains into a vision-language model using layer-local teacher–student activation gaps (ReGap) and regression-based edits to selected MLP key–value neurons (ReKey), without gradient-based training.
- ![Paper][paper] **[ICML 2026, arXiv:2607]** [Modular Pretraining Enables Access Control](https://arxiv.org/abs/2607.08077)
  - `Regime: Param-Level`; `Target: Subspace`; `Site: MLP / Weights`
  - *TL;DR:* Routes dual-use knowledge into isolated parameter modules during pretraining (e.g., via GR-MoE) so hazardous capabilities can be cleanly toggled off at deployment, proving far more robust than post-hoc unlearning.
- ![Paper][paper] **[ICML 2026, arXiv:2605]** [Tiny Brains, Giant Impact: Uncovering the Keystone Neurons of LLM with Just a Few Prompts](https://arxiv.org/abs/2605.24846)
  - `Regime: Param-Level`; `Target: Neuron`; `Site: MLP / Attn / Weights`
  - *TL;DR:* Identifies a sparse set of "keystone neurons" (<0.2%) via activation analysis and ablation, showing that updating only their weights rivals full SFT.
- ![Paper][paper] **[NeurIPS 2024, arXiv:2405]** [Safe LoRA: The Silver Lining of Reducing Safety Risks when Finetuning Large Language Models](https://arxiv.org/abs/2405.16833) ([Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/77baa7c2a3a675823e89131698fd6e19-Abstract-Conference.html), [Code](https://github.com/IBM-Labs/SafeLoRA))
  - `Regime: Param-Level`; `Target: Subspace`; `Site: Weights`
  - *TL;DR:* Projects LoRA weight updates onto a safety-aligned subspace derived from base vs. aligned model weights to preserve safety during fine-tuning.
- ![Paper][paper] **[ICML 2024, arXiv:2402]** [Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications](https://arxiv.org/abs/2402.05162)
  - `Regime: Read-Only / Param-Level`; `Target: Neuron / Subspace`; `Site: Weights`
  - *TL;DR:* Identifies sparse safety-critical neurons and low-rank subspaces (~3% of weights) whose pruning disproportionately compromises safety alignment.
- ![Paper][paper] **[ACL 2022, arXiv:2104]** [Knowledge Neurons in Pretrained Transformers](https://arxiv.org/abs/2104.08696)
  - `Regime: Read-Only / Param-Level`; `Target: Neuron`; `Site: MLP / Weights`
  - *TL;DR:* Uses integrated gradients to attribute factual knowledge to specific FFN neurons and demonstrates targeted editing by suppressing or amplifying them.

---

## 📊 Part IV: Evaluation, Surveys & Tools

### Benchmarks & Critical Surveys
- ![Preprint][preprint] **[arXiv:2612]** [A Two-Axis Evaluation Metric for Trustworthiness in Sparse Autoencoders for Mechanistic Interpretability](https://arxiv.org/abs/2612.18644)
  - *TL;DR:* Audits SAE reconstruction/OOD separately from concept decodability in surfaced top-k latents; a recovery-gap on a public SAE shows faithful reconstruction need not preserve a concept in the displayed explanation, without establishing causal feature use.
- ![Preprint][preprint] **[arXiv:2612]** [Understanding and Harnessing Latent Knowledge in Large Foundation Models](https://arxiv.org/abs/2612.17246) ([Resources](https://github.com/muzishen/Awesome-Latent-Knowledge))
  - *TL;DR:* Surveys latent-knowledge discovery, activation-based elicitation, and cross-model reuse, separating decodability from causal use and elicitation from new learning while assessing donor dependence, retained capabilities, and evidence quality.
- ![Preprint][preprint] **[arXiv:2612]** [Probe Hygiene: Same Hidden States, Opposite Probe Conclusions](https://arxiv.org/abs/2612.16903) ([Code](https://github.com/keepkeen/probe-hygiene))
  - *TL;DR:* Audits hidden-state probes with paired prompt interventions, nested configuration selection, and strong text/output baselines, showing that pipeline choices can reverse conclusions from the same representations without establishing causal use.
- ![Blog][blog] **[Anthropic, 2026-12-03]** [Interpretability Team Priorities Update](https://transformer-circuits.pub/2026/priorities-update/index.html)
  - *TL;DR:* Outlines Anthropic's shift toward near- and medium-term AI safety—prioritizing activation decoding for white-box monitoring, behavior root-causing, and localized mechanistic analysis on native components over full-model decomposition.
- ![Blog][blog] **[OpenAI, 2026-12-03]** [How We Measure Alignment](https://openai.com/index/how-we-measure-alignment/)
  - *TL;DR:* Details OpenAI's three-pillar alignment measurement framework—static evals, training/deployment monitoring, and adversarial auditing—highlighting how growing eval-awareness limits black-box testing.
- ![Preprint][preprint] **[arXiv:2611]** [Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety](https://arxiv.org/abs/2611.08438)
  - *TL;DR:* A comprehensive 2026 survey synthesizing modern representation and mechanistic interpretability—from Logit/J-Lens and LatentQA to Transcoders, Model Diffing, and Steering—for AI safety.
- ![Preprint][preprint] **[arXiv:2610]** [RealControlBench: A Benchmark for Interpretability-Informed Fine-Grained Control of LLMs and Agents](https://arxiv.org/abs/2610.27295)
  - *TL;DR:* Evaluates steering across instruction following, agentic tool use, reasoning performance and length, and trajectory-conditioned safety awareness, jointly measuring target control, capability preservation, and robustness.
- ![Preprint][preprint] **[arXiv:2610]** [Sparse Autoencoders for Mechanistic Interpretability in NLP: A Critical Survey of Recoverability, Interpretability, and Utility](https://arxiv.org/abs/2610.20139)
  - *TL;DR:* Critically synthesizes SAE research across recoverability, semantic interpretability, mechanistic faithfulness, and downstream NLP utility.
- ![Blog][blog] **[LessWrong, 2026-09-23]** [WorkspaceBench: Evaluating Interpretability Methods for the Global Workspace](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the)
  - *TL;DR:* Evaluates single- and multi-token activation readers on 3,356 questions across 27 families of workspace tasks, including intermediate computation, safety-relevant content, and hallucination-focused evaluations.
- ![Paper][paper] **[NeurIPS 2026, arXiv:2602]** [Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models](https://arxiv.org/abs/2602.04896) ([IBM blog, 2026-12-04](https://research.ibm.com/blog/a-lightweight-way-to-steer-ai-models-carries-a-hidden-safety-cost))
  - *TL;DR:* Finds that utility-oriented activation steering can weaken refusal behavior and amplify black-box jailbreaks in the tested models, motivating safety and utility evaluation of each steered configuration.
- ![Paper][paper] **[ICML 2026, arXiv:2506]** [Position: Use Sparse Autoencoders to Discover Unknowns](https://arxiv.org/abs/2506.23845) ([Proceedings](https://proceedings.mlr.press/v306/peng26p.html))
  - *TL;DR:* Argues that while linear probes and prompting outperform SAEs on known-concept detection and steering, the irreplaceable value of SAEs lies in unsupervised discovery of unknown concepts.
- ![Blog][blog] **[Google DeepMind, 2025-03-26]** [Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research (GDM Mech Interp Team Progress Update #2)](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)
  - *TL;DR:* Reports that SAE-based probes underperform simple dense linear probes on OOD harmful-intent detection, marking a pivotal shift toward more pragmatic interpretability evaluation.
- ![Paper][paper] **[ICML 2025, arXiv:2503]** [SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability](https://arxiv.org/abs/2503.09532)
  - *TL;DR:* Evaluates SAE architectures across eight diverse metrics including feature absorption, spurious correlation removal, unlearning, and automated interpretability.
- ![Preprint][preprint] **[arXiv:2501]** [AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders](https://arxiv.org/abs/2501.17148)
  - *TL;DR:* Establishes a rigorous benchmark comparing SAEs, linear probing, and prompting/fine-tuning baselines on concept detection and model steering.

### Open-Source Libraries
- **[2026]** **[neuron-lens (`stdlogits`)](https://github.com/stdlogits/neuron-lens)** — Open catalog and R-Lens / S-Lens toolkit (`stdlogits/rs-lenses`) reading MLP neurons and attention heads across Qwen3 and Gemma 4 (text, vision, and audio) from weights, activations, and token drivers.
- **[2026]** **[VLMProbe](https://github.com/ubc-tea/vlm-probe)** ([arXiv:2610](https://arxiv.org/abs/2610.33072)) — Unified model-bound interpretability library for VLMs, LLMs, and ViTs, integrating lens readouts (Logit, Tuned, Attention, Jacobian, MJ-Lens, Patchscopes), attention attributions, causal interventions, and SAEs.
- **[2026]** **[jacobian-lens (`jlens`)](https://github.com/anthropics/jacobian-lens)** — Anthropic's official reference implementation for fitting, applying, and visualizing Jacobian Lenses (J-Lens) on Hugging Face decoder models.
- **[2024]** **[SAELens](https://github.com/jbloomAus/SAELens)** — End-to-end library for training, analyzing, and evaluating Sparse Autoencoders.
- **[2024]** **[pyreft](https://github.com/stanfordnlp/pyreft)** — Official library for training and applying Representation Finetuning (ReFT) interventions.
- **[2024]** **[nnsight](https://github.com/ndif-team/nnsight)** — Flexible framework for inspecting and intervening on any PyTorch model, including remote execution on frontier-scale open models.
- **[2023]** **[Neuronpedia](https://www.neuronpedia.org/)** — Interactive web platform for browsing SAE features, live activation steering, and attribution graphs.
- **[2022]** **[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)** — Standard PyTorch library for caching and hooking internal activations of transformer models.

---

## 🤝 Contributing

Contributions are welcome! To keep this repository focused and high-signal:
1. Only submit work centered on **internal representations, hidden states, neurons, or representation-guided weight control**.
2. Start each entry with the appropriate badge (`![Blog][blog]`, `![Paper][paper]`, or `![Preprint][preprint]`), followed by `[Org, YYYY-MM-DD]` (for blogs) or `[Venue, arXiv:YYMM]` (for papers), the metadata line (`Regime`; `Target`; `Site`; optional `Modality`), and a concise one-sentence `*TL;DR:*`.
3. Place the entry in the appropriate stage (Part I, II, or III), or Part IV for evaluation/tools, in **reverse chronological order** using the original release date.
4. Verify the title, linked paper ID, publication status, and original release date against a primary source; do not infer acceptance from an under-review submission. Link a paper and its companion blog within one entry where appropriate.
5. Keep general prompt/memory/harness-only agent updates outside this list unless internal representations are central to the method. Distinguish monitoring, inference-time feedback control, and parameter updates from demonstrated recursive self-improvement.

<!-- Badge Reference Definitions (Notion Pastel Style) -->
[blog]: https://img.shields.io/badge/Blog-FFEDD5?style=flat
[paper]: https://img.shields.io/badge/Paper-DBEAFE?style=flat
[preprint]: https://img.shields.io/badge/Preprint-F1F5F9?style=flat
