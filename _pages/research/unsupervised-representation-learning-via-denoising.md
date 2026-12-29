---
layout: archive
permalink: /research/unsupervised-representation-learning-via-denoising/
title: "Unsupervised representation learning via denoising"
author_profile: false
---

[← Back to Research](/research/)

# Unsupervised representation learning via denoising

> **Research question:** What semantic representations emerge from unconditional denoising?

Diffusion models learn probability densities by estimating the score with a neural network trained to denoise. What kind of representation arises within these networks, and how does this relate to the learned density? In the paper below, we show that **a fully unsupervised notion of semantic similarity arises from the task of denoising ...**

  

We studied a fully convolutional UNet trained to estimate the score at all noise levels. Importantly, to isolate the effect of the objective, we remove all the conditioning information (e.g. labels, text, exemplar image, etc) during training. It is remarkable how far the objective goes! 

First we show that denoising starts at the bottom block, and then continues with coarse to fine conditioning in the decoder. Interestingly, consistent with our simplified UNet (see the previous project), encoder blocks only "prepare" the image for denoising even though they are non-linear here. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/reps.001.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
    
  </span>
</p>

We also show the representation in the bottom block is most robust to noise level, so we focus on that in this paper. Take the vector of spatial averages of the channels in the last layer of the middle block. A k-means clustering of these vectors reveals that semantically similar images are near each other in this latent space: **a fully-unsupervised bottom-up notion of similarity arises from the task of denoising (or noisy score estimation)!** This notion of similarity is only partially aligned with object classes. For a model trained on ImageNet, Images within a cluster are visually similar and share global organization and semantic patterns, but they are not necessarily from the same class: dogs are clustered based on their pose, but not their breed. What is captures is “the gist of a scene.” [Oliva 2005]

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/emergent_clusters.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">    
  </span>
</p>

Two intriguing properties of the latent space are: the representation is sparse (most channels are off for a given image) and selective (a different subset of channels is activated for different images). A direct consequence of these properties is that the representation lies on a union of low-dimensional subspaces. From a geometric point of view: the denoising objective alone transforms a union of manifolds in the pixel space to a union of subspaces in the latent space. Within each subspace lies a cluster of image representations that are semantically similar. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/reps.002.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
    
  </span>
</p>

We further study this representation using a stochastic reconstruction algorithm: We sample from the density learned by the model while conditioning the trajectory on the model’s own representation of a target image. The algorithm alternates between a score step and a guidance step which matches the representation of the sample to that of the target. For a given target image, this algorithm generates samples that are similar to the target in the global features but different from it in location-non specific details. Some examples (each group shows 8 samples generated with internal representation matched to the (center) target image)

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/reps.003.png" alt="Project schematic" width="100%"><br>
      <span style="font-size: 0.80em; color: #555;">
    
  </span>
</p>

**Reference:**
ZK, Mallat, Simoncelli, Unconditional CNN denoiser contain sparse semantic representations of images. arXiv, 2025.<br>
 [PDF](https://arxiv.org/pdf/2506.01912)

<div style="height:30px;"></div>
