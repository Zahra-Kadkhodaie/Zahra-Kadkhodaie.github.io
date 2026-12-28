---
permalink: /research/dnn-denoisers-learn-geometry-adaptive-harmonic-bases-gahb/
title: "DNN denoisers learn Geometry-adaptive harmonic bases (GAHB)"
author_profile: true
---

[← Back to Research](/research/)

# DNN denoisers learn Geometry-adaptive harmonic bases (GAHB)

> **Research question:** What geometric harmonic patterns emerge inside a denoiser?

We made the idea of soft projection in an adaptive basis more precise in the paper below...

  

Investiagting the denoising mapping in the case of synthetic images where we know the optimal solution reveals that the adpative bases can be characterize with two classes of harmonics: one-dimensional oscilating patterns along the contours and two-dimensional oscillating patterns in the flat backgrounds. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/github_fig2.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
          Fast decay of eigen values, and top eigen vectors obtained from the Jacobian of a model trained on CelebA dataset, evaluated at the shown noisy image. We observe 1-D and 2-D oscillating patterns with increasing frequency as a function of eigen value. 
  </span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/eigenvectors_circles.png" alt="Project schematic" width="50%"><br>
      <span style="font-size: 0.80em; color: #555;">
          Top eigen vectors of of the Jacobian obtained from a model trained on disc images, evaluated at a slightly noisy disc image. The top eigen vectors span the tangent plane of the 5-dimensional synthesis image manifold, evaluated at one noisy image. The next five eigen values are not zero, which results in a sub-optiml denoising MSE. The network fails to lean the optimal solution due to its preference for GAHBs. 
  </span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/eigenvectors_blurred_sig_100.png" alt="Project schematic" width="60%"><br>
      <span style="font-size: 0.80em; color: #555;">
          Top eigen vectors of of the Jacobian obtained from a model trained on synthetic images (C-alpha), evaluated at a noisy image. For this class of images, the optimal densoising is obtain within a GAHBs basis. The model learns the optimal solution (see paper for results). 
  </span>
</p>

From a mechanistic perspective, the harmanics arise from the convolutional layers. However, these harmonics are way more sophisticated than their precedator, the Fourier basis (weiner filter), due to the non-linearities of the network. Understanding the exact relationship between the GAHBs and the cascade of operations in the network remains to be understood. 

**Refrence** <br>
ZK, Guth, Simoncelli, Mallat, Generalization in diffusion models arises from geometry-adaptive harmonic representations. ICLR, 2024 (Best paper award & oral). <br>
 [PDF](https://openreview.net/pdf?id=ANvmVS2Yr0) | [Project page](https://github.com/LabForComputationalVision/memorization_generalization_in_diffusion_models)
