# 🤖 DiT Flow-Matching Policy for Bimanual Manipulation

> A transformer-based robotic policy that combines Flow Matching generative modeling with a Diffusion Transformer (DiT) action head for high-fidelity bimanual manipulation.

**University of Pennsylvania**  
*Luying Zhang · Siyuan Huang · Hema Priya Pothumarthi*

---

## Overview

[Diffusion Policy](https://arxiv.org/abs/2303.04137) has demonstrated strong performance in robotic manipulation, but its CNN-based backbone and reliance on DDPM/DDIM sampling introduce two key bottlenecks:

- **Slow inference** — DDPM requires ~100 denoising steps; DDIM requires 16, both incurring significant latency for real-time control
- **Limited capacity** — the Conditional-UNet compresses all observations into a single latent vector, creating a representational bottleneck

This project addresses both limitations by replacing the generative backbone with **Flow Matching** and the denoising network with a **Diffusion Transformer (DiT)** action head, evaluated on a real-world bimanual pouring task.

---

## Key Contributions

- **Flow-Matching Scheduler** — Implemented a custom `FlowMatchingScheduler` following the `diffusers` library interface, replacing DDPM/DDIM with an ODE-based optimal-transport path that reduces inference to just 8–10 denoising steps with negligible performance loss

- **DiT Action Head (ActionDiT)** — Designed and implemented a transformer-based action head comprising N DiT blocks with self-attention over state/action tokens and cross-attention to vision features from a SigLIP ViT encoder, inspired by GR00T-N1's architecture but scaled down to 141M parameters for single-task specialist policy learning

- **VR Teleoperation & Data Collection** — Built the teleoperation data collection pipeline using a Meta Quest 3 VR interface developed in Unity (C#), streaming 6-DOF controller poses at 200 Hz and mapping them to Cartesian end-effector targets on a tabletop Bi-XArm setup; collected 1,000 demonstrations (~4 hours) of a bimanual bean-pouring task

---

## Architecture

The policy follows an encoder–decoder transformer structure:

```
RGB Observations (224×224)
        ↓
  SigLIP ViT Encoder  (fine-tuned, frozen keys/values)
        ↓
  14×14 visual tokens
        ↓
  DiT Action Head — N blocks:
    ├── Self-attention (state + action tokens)
    ├── FFN
    └── Cross-attention (← visual tokens)
        ↓
  MLP Decoder → velocity field v(xₜ, t)
```

**Model size:** 141M parameters (ActionDiT-s)  
**Observation encoder:** `timm/vit_base_patch16_siglip_224`  
**Action chunk length:** 32 (16 executed per rollout)

### Flow Matching Objective

The policy learns a velocity field by minimizing:

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{\mathbf{x}_1, \mathbf{x}_0, t} \left[ \| v_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0) \|_2^2 \right]$$

where $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$ is the linear OT interpolation path. At inference, the policy integrates forward using 10 Euler steps from Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(0, I)$.

---

## Task & Dataset

**Task:** Bimanual bean pouring — pick up two cups simultaneously, lift the measuring cup ~20cm, pour beans into the red cup, and place both cups back.

**Data collection setup:**
- Platform: Tabletop Bi-XArm
- Interface: Meta Quest 3 VR teleoperation (Unity / C#)
- Sensors: 3× Intel RealSense RGB cameras (1 fixed head + 2 wrist)
- Robot proprioception: end-effector pose, joint angles, gripper state
- Frequency: 30 Hz collected, 15 Hz sampled for training
- Dataset: 1,000 demonstrations (~4 hours)

---

## Results

### Flow Matching vs. DDPM / DDIM (CNN backbone)

| Model | Denoising Steps | Inference (ms) | Pickup | Pour-Place |
|-------|----------------|----------------|--------|------------|
| diffpo-fm | 16 | 79 | 92% | 82% |
| **diffpo-fm** | **8** | **45** | **88%** | **80%** |
| diffpo-ddpm | 100 | 410 | 90% | 80% |
| diffpo-ddim | 16 | 80 | 86% | 72% |

> Flow Matching with **8 steps** matches DDPM with **100 steps** — a 12.5× inference speedup.

### DiT Flow-Matching vs. CNN Flow-Matching

| Model | Inference (ms) | Pickup | Pour-Place | Corner Cases |
|-------|----------------|--------|------------|--------------|
| diffpo-fm | 45 | 90% | 80% | 10% |
| **dit-fm** | **58** | **100%** | **94%** | **60%** |

> The DiT backbone achieves **perfect pickup accuracy** and **6× better generalization** to out-of-distribution cup placements, with only 13ms additional inference overhead.

### Key Findings

- **Flow Matching** delivers faster inference with comparable task performance to DDPM/DDIM
- The **DiT action head** dramatically improves generalization to unseen configurations — the CNN baseline fails almost entirely on corner cases, while DiT-FM succeeds 60% of the time
- The ViT encoder provides richer visual representations that the Conditional-UNet cannot exploit, as scaling it causes the UNet capacity to explode

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1e-4 (1e-5 for SigLIP) |
| Betas | (0.9, 0.95) |
| Weight decay | 1e-6 |
| Scheduler warmup | 1000 steps |
| EMA decay | 0.99 |
| Epochs | 30 |
| Hardware | RTX 4090 (12GB VRAM) |

---

## Implementation

The policy model follows the [LeRobot](https://github.com/huggingface/lerobot) `PretrainedPolicy` convention for seamless integration with its training and dataset interfaces. The dataset is organized in LeRobot format using `LeRoboDataset`.

---

## Limitations & Future Work

- Policy is trained on a single task with a fixed scene layout; generalization to broader task distributions remains to be validated
- The transformer backbone incurs higher memory and training-time compute than lightweight CNNs
- Data collection via VR teleoperation is manually intensive — scaling to larger datasets would benefit from automated or scripted collection
- Simulation evaluation is not yet included; real-robot results alone may not fully characterize the policy

---

## References

1. Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, arXiv 2303.04137, 2024
2. Peebles & Xie, *Scalable Diffusion Models with Transformers (DiT)*, ICCV 2023
3. Liu et al., *RDT-1B: A Diffusion Foundation Model for Bimanual Manipulation*, arXiv 2410.07864, 2024
4. Zhai et al., *SigLIP: Sigmoid Loss for Language Image Pre-Training*, ICCV 2023
5. Lipman et al., *Flow Matching for Generative Modeling*, arXiv 2210.02747, 2022
6. Ho et al., *DDPM*, arXiv 2006.11239, 2020
7. Song et al., *DDIM*, arXiv 2010.02502, 2020
8. Nvidia et al., *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots*, arXiv 2503.14734, 2025

---

## Authors

| Name | Affiliation |
|------|-------------|
| Luying Zhang | University of Pennsylvania |
| Siyuan Huang | University of Pennsylvania |
| Hema Priya Pothumarthi | University of Pennsylvania |

---

*University of Pennsylvania · Robotics Research Project*
