---
layout: archive
title: "Can diffusion models sample without being told the noise level?"
permalink: /research/blind-denoising-diffusion-models/
author_profile: false
---

[← Back to Research](/research/)

# Can diffusion models sample without being told the noise level?

Standard diffusion models receive the noise level as an input and follow a prescribed noise schedule during sampling. This setup assumes the model knows which noise level produced its current input. In high dimensions, even a small mismatch between the actual and assumed noise levels can make the model use the wrong score.

In this work, we study **blind denoising diffusion models (BDDMs)**, which do not receive the noise level during training or sampling. Instead, the denoiser estimates the noise level from the noisy sample itself. We explain why this can work when the data have low intrinsic dimension relative to the ambient dimension: noisy samples concentrate in a way that makes the noise level reliably estimable from a single observation.

This leads to an adaptive sampling process with no externally prescribed noise schedule. The model’s denoising residual determines the step size, so different samples can take different numbers of steps. We give conditions under which the resulting dynamics track the appropriate sequence of noise-smoothed data distributions, and bound the excess error from noise estimation in terms of the ratio between intrinsic and ambient dimensions.

The same concentration phenomenon has two effects: it can make noise-conditioned models sensitive to schedule mismatch, while helping blind models infer the noise level. In experiments, BDDMs produce samples that more closely resemble the data than standard diffusion models in matched settings.

**Reference:**  
Kadkhodaie, Z., Pooladian, A. A., Chewi, S., & Simoncelli, E. P. *Blind denoising diffusion models and the blessings of dimensionality.* [arXiv:2602.09639](https://arxiv.org/abs/2602.09639), 2026.
