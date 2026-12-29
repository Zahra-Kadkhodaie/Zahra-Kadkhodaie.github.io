---
layout: archive
permalink: /research/stochastic-solutions-to-linear-inverse-problems-using-diffusion-models/
title: "Stochastic solutions to linear inverse problems using diffusion models"
author_profile: false
---

[← Back to Research](/research/)

# Stochastic solutions to linear inverse problems using diffusion models

> **Research question:** Can a learned image prior solve general linear inverse problems?

In the paper below, we introduced an algorithm to solve *any* linear inverse problem by sampling from a posterior. The posterior is built by combining the prior implicit in a denoiser and the likelihood function which returns partial meaurement of an image. Examples are low resolution image, missing pixels, blurred image, etc. The advantage of Bayesian approach is its universality. Once you have a "good" prior, you can utilize it to solve any inverse problems. This paper shortly preceded the wave of "diffusion models", so the phrase does not apprear in the title, but variations of the algorithm emerged in the lietrature under the umberela of **solving inverse problems using diffusion models...**

  

**Reference:** <br>
ZK & Simoncelli, Solving linear inverse problems using the prior implicit in a denoiser. arXiv, July 2020.  [PDF](https://arxiv.org/pdf/2007.13640) | [Project page](https://github.com/LabForComputationalVision/universal_inverse_problem)<br>
Later published as: ZK & Simoncelli, Stochastic Solutions for Linear Inverse Problems using the Prior Implicit in a Denoiser. NeurIPS, 2021. [PDF](https://proceedings.neurips.cc/paper/2021/hash/6e28943943dbed3c7f82fc05f269947a-Abstract.html)  <br>
