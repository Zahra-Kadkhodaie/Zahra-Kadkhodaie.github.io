---
permalink: /research/conditional-locality-of-image-densities/
title: "Conditional locality of image densities"
author_profile: true
---

[← Back to Research](/research/)

# Conditional locality of image densities

> **Research question:** Can multiscale conditional locality explain how U-Nets learn image densities?

We showed that diffusion models can overcome the **curse of dimensionality** and generalize beyond the training set. But how do they achieve this feat? What are the **inductive biases** that lead to learning the score? How can they learn a high dimensionality density with finite data? In the paper below, we showed that one property of the image densities that's leverged by the network is the locality of the conditional densities ...

  

To understand this, we need to open the black box of the DNN denoisers to understand how it works. We took a step in this direction by studying a somewhat **simplified UNet architecture.** How did we modify the UNet without hurting its performace? We replaced its encoder path with a multi-scale wavelet transform (Haar filter more specfically). It is simply a linear orthogonal transform ($$W$$) which is implemented by only 4 convolutional filters: three of them extract the details,$$\bar{x_j}$$,  (vertical, horizontal, diagonal differences) and one holds on to the low-resolution coarser content (2x2 averaging). We apply the same 4 filters on the low-resolution image, and keep repeating it to create mutiple blocks. $$j$$ denotes depth of the scale ($$j=0$$ is the input level, and $$j=J$$ is the deepest scale - the bottom block). Using this representation gaurantees that different scales do not overlap, making the model more analyzable. <br>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/wavelet_decom.png" alt="Project schematic" width="70%"><br>
      <span style="font-size: 0.80em; color: #555;">
    Multi-scale wavelet decomposition of a clean image. This cascade coefficients is used as a substitute for the encoding path of a UNet. 
  </span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/UNet_upside.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
    A simplified UNet (upside-down) with a linear encoder path. The encoder consists of a multi-scale wavelet decomposition. 
  </span>
</p>

We hypothesized that the UNet overcomes the curse of dimensionality by factorizing the density, $$p(x)$$, into a series of **lower-dimensional** conditional densities. It learns a density of the low-dimensional lowest resolution image, $$p(x_J)$$,which captures long range global dependencies. The location information is preserved thanks to the the zero-padding boundary handling that breaks translation equivariance. For the details it learns low-dimensional density of details conditioned on the coarser from the previous block. <br>

$$p(x_0 )  = p(x_J) \Pi_{j=1}^J p(\bar{x_j} | x_j)$$ 

But does it make sense to assume the conditional densities are low-dimensional?! The answer is yes! **The reduction in dimensionality comes from the conditional-locality of the details density**. In other words, $$p(\bar{x_j})$$ is not necessarily low-dimensional, but 
$$p(\bar{x_j} | x_j)$$ 
is: knowing the coarser structure in the image (e.g. blurred outline of a face), we only need a small neighborhood around a pixel to denoise it (or add details). In other words, we are assuming a hierarchical markov property over the details values, and our experiments show that this assumption is aligned with true data structure. We tested this hypothesis by making the Receptive Field (RF) of the decoder blocks as small as $$9 \times 9$$ for input images of size $$320 \times 320$$ and observed almost no reduction of performance! 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/local-cond.png" alt="Project schematic" width="40%"><br>
      <span style="font-size: 0.80em; color: #555;">
          Conditioning on a small neighborhood of the low-resolution image, the density over the details can be model by a Markov Random Field, where only dependencies on a small neighborhood are needed. 
  </span>
</p>

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/MS_comparisons.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
    
  </span>
</p>

This model can be used to generate images, like a UNet. For comparison, we show a sample generated from a model without coarse-to-fine conditioning with comparable number of parameters. **These results show that we can reduce the number of parameters drastically if the architecture leverges structure in the image correctly.**

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/syntheis_MS.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
    
  </span>
</p>

ZK, Guth, Mallat, Simoncelli, Learning multi-scale local conditional probability models of images. ICLR, 2023 (Oral). <br>
  [PDF](https://openreview.net/pdf?id=VZX2I_VVJKH) | [Project page](https://github.com/LabForComputationalVision/local-probability-models-of-images)
