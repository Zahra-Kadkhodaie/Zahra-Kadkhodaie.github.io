---
layout: archive
permalink: /research/learning-normalized-image-density-rather-than-the-score/
title: "Learning normalized image density rather than the score"
author_profile: false
---

[← Back to Research](/research/)

# Learning normalized image density rather than the score

> **Research question:** Can we learn normalized image probabilities directly instead of only their score?

Can the embeded prior in a denoiser be made more explict by predicting the energy ($$-\log p$$) rather than the score ($$ \nabla \log p$$)? 

  

There are two main problems to tackle to make this happen: 1) finding the right architecture and 2) normalizing the density. Neither of these problems exit for score models. Architecures have been refined, through a collective effort, to have the right inductive biases. This evolution has not happened for energy models, putting them at a considerable disadvange. Additionally, in score models, the normalizing factor is eliminated thanks to the gradient. In the paper below, we introduced two simple tricks to overcome these two issues and learn $$\log p$$ directly. 

First, we showed that score model architetures can be re-purposed for energy models, by setting the energy to be 

$$U_{\theta}(y, t) =  \frac{1}{2} \langle y , s_{\theta}(y,t) \rangle$$

Second, to get the normalization factor right (up to a global constant), we add a regularization term to the loss function that gaurantees the diffusion equation hold across time (noise levels). 

$$
\ell_{\rm TSM}(\theta,t) = \mathbb{E}_{x,y} \left[{ \left( {\partial_t U_{\theta}(y,t) - \frac{d}{2t} + \frac{\Vert{y-x}\Vert^2} {2t^2}} \right)^2}\right]
$$

In effect, minimizing this term ties together the normalization factors of individual $$p(y,t)$$. Since the diffused density models are tied together, after training, we can set the normalization factor of $$p(y,t=0)$$ by analytcically computing it for $$p(y,t \to \infty)$$ (Standard Gaussian) and then transferring it to $$p(x)$$. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/diffusing_barrier_decorated.png" alt="Project schematic" width="30%"><br>
      <span style="font-size: 0.80em; color: #555;">
  </span>
</p>

These two changes do not deteriorate denoisnig performance. This implies the minimizers of the two terms in the dual loss do not fight but reinfornce one another. A model trained using these two tricks returns $$\log p(x)$$ in only one forward pass: **1000 times** faster than cumbersome computation using a score model. 

A good energy model assigns low energy to in-distribution images. We test this on a model trained on ImageNet and show that $$-\log p(x)$$ are within the state-of-the-art range. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/table2.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
  </span>
</p>

A nice consequence of having direct access to $$\log p(x)$$ is that we can now explore image probabilies and study how they relate to image structrues. A surprising (even shocking!) observation is **the unbelievably vast range of natural image probabilities**. Unlike the common assumption about image distributions, images vary in their probability by a factor of $$10^{14,000}$$ (no concentration!). This implies that **rare events in the space of images are not so rare** when you think about probabilty mass: the volume of the level sets of log probabilties has to be proportional to the inverse of $\log p(x)$. There are many more low probability images than high probability ones.  

Additionally, there is a **perceptual component** strongly tied to the probablity of an image: high probablity images contain more flat regions while low probability images contain lots of details and smaller features which makes them less denoisable. 

<p align="center" markdown="1">
<img src="https://zahra-kadkhodaie.github.io/images/gumble.png" alt="Project schematic" width="90%"><br>
      <span style="font-size: 0.80em; color: #555;">
          Histogram of log probabilities of images in the ImageNet dataset. Color-coded arrows
indicate values for the example images on the right. 
  </span>
</p>   

**Reference:**  <br>
Guth, ZK & Simoncelli, Learning normalized image densities via dual score matching. NeurIPS, 2025  [PDF](https://arxiv.org/pdf/2506.05310) <br>

<div style="height:30px;"></div>
