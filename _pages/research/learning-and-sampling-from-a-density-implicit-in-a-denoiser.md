---
permalink: /research/learning-and-sampling-from-a-density-implicit-in-a-denoiser/
title: "Learning and sampling from a density implicit in a denoiser"
author_profile: true
---

[← Back to Research](/research/)

# Learning and sampling from a density implicit in a denoiser

> **Research question:** Can a denoiser reveal the image prior it learned—and let us sample from it?

Before deep learning, one of the major approches to solve Gaussian denoising problem (as well as other inverse problems) was to **assume** a prior over the space of images (e.g. Gaussian, Union of subspaces, Markov random fields) and then estimate a solution in a Bayesian framework. The denoiser performance depended on how well this prior approximated the "true" images density. Designing image priors, however, is not trivial and progress relied on **empirical findings about image structures** -- like spectral, sparsity, locality -- which led to a steady but slow improvments.

Deep learning revolution upended this trend. We gained access to computrational tools to learn, with unprecedented success, complex high-dimensional mappings for tasks such as denoising, segmentation, classification, etc. without assuming a prior. Yet this phenomenal performance raises a question: **what is the prior that the learned mapping impliciltly relies on? ...** 

  

Remarkably, in the case of Gaussian denoising, the relationship between the denoising mapping and the prior is exact and explicit, thanks to a classical statistics result [Robin 1956, Miyasawa 1961]: 

$$ \hat{x}(y) = y + \sigma^2 \nabla_y \log p (y)$$

See [Raphan 2011](https://www.cns.nyu.edu/pub/eero/raphan10.pdf) for proof.

A Deep Neural Network (DNN) denoiser, $$\hat{x}_{\theta}(y)$$, hence, computes the score (gradient of the log probablity) of noisy images, $$y$$. When the DNN denoiser learns to solve the problem at all nosie levels, it could be used in an iterative **coarse-to-fine gradient ascent algorithm**  to sample from the density embedded in the denoiser. We introduced this algorithm in the paper below. Its core idea is similar and concurrent to what became known as **diffusion models**.  

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/manifold_diffusion2.png" alt="Project schematic" width="90%"><br>
  <span style="font-size: 0.80em; color: #555;">
    A two-dimensional simulation of the sampler. Right panel shows trajectory of our iterative coarse-to-fine sampling algorithm, starting from the same initial values y (red points) of the first panel. The trajectories are curved, and always arrive at solutions on the signal manifold.
  </span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/trajectory_mnist.png" alt="Project schematic" width="70%"><br>

  <span style="font-size: 0.80em; color: #555;">
    Example sampling trajectory for a model trained on MNIST images.
  </span>
</p>
  

Two key properties of our algorithm are that 1) the denoiser is noise-level-blind -- it does not take as input $$\sigma$$. This allows an **adaptive noise schedule during sampling**, where the step size depends on the noise amplitute estimated by the model. 
2) The injected noise at each iteration can be tuned to **steer the sampling trajectory toward lower- or higher-probability regions** of the distribution, with guaranteed convergence.

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/convergence.png" alt="Project schematic" width="70%"><br>
<span style="font-size: 0.80em; color: #555;">
Left: Noise level of the sample as a function of iteration in synthesis, shown for 3 levels of injected noise. More noise (smaller beta) results in more steps. Right: Adaptive algorithm results in varying number of steps for different samples. 
</span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/beta_effect.png" alt="Project schematic" width="50%"><br>
      <span style="font-size: 0.80em; color: #555;">
More noise during synthesis results in higher probability images (right panel) by escaping smaller maxima (model trained on patches of grayscale images). 
  </span>
</p>
**Reference:** <br>
ZK & Simoncelli, Solving linear inverse problems using the prior implicit in a denoiser. arXiv, July 2020.  [PDF](https://arxiv.org/pdf/2007.13640) | [Project page](https://github.com/LabForComputationalVision/universal_inverse_problem)<br>
Later published as: ZK & Simoncelli, Stochastic Solutions for Linear Inverse Problems using the Prior Implicit in a Denoiser. NeurIPS, 2021. [PDF](https://proceedings.neurips.cc/paper/2021/hash/6e28943943dbed3c7f82fc05f269947a-Abstract.html)  <br>
