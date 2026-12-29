---
layout: archive
permalink: /research/
title: Research
author_profile: false
---

<style>
.research-theme{margin:2.2em 0 3em}.research-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1.1em}.research-card{display:block;border:1px solid #ddd;border-radius:8px;padding:1em;color:inherit;text-decoration:none;transition:box-shadow .15s,transform .15s}.research-card:hover{box-shadow:0 4px 16px #0002;transform:translateY(-2px);text-decoration:none}.research-card img{display:block;width:100%;height:145px;object-fit:contain;margin-bottom:.8em}.research-card h3{margin:.25em 0;font-size:1.05em}.research-card-placeholder{display:flex;height:145px;align-items:center;justify-content:center;background:#f4f4f4;margin-bottom:.8em}.research-question{font-size:.95em;line-height:1.45}.emphasis-text { color: #9B2226; }
.page__content a.research-card,
.page__content a.research-card:hover,
.page__content a.research-card:focus,
.page__content a.research-card:visited {
  text-decoration: none !important;
  border-bottom: 0 !important;
}

.page__content a.research-card h3,
.page__content a.research-card .research-question {
  text-decoration: none !important;
  border-bottom: 0 !important;
}
}
</style>

I study how deep generative models learn image distributions, generalize beyond their training data, and develop useful internal representations. These projects connect the foundations of learned image densities to model evaluation and inverse problems. **Select a question to read the project summary.**

<section class="research-theme">
<h2><span class="emphasis-text">Learning and Sampling</span></h2>
<div class="research-grid">
<a class="research-card" href="/research/learning-and-sampling-from-a-density-implicit-in-a-denoiser/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/manifold_diffusion2.png" alt="Figure for Learning and sampling from a density implicit in a denoiser" loading="lazy">
<h3>Learning and sampling from a density implicit in a denoiser</h3>
<div class="research-question">Can a denoiser reveal the image prior it learned—and let us sample from it?</div>
</a>
<a class="research-card" href="/research/blind-denoising-diffusion-models/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/bddm_fig.png" alt="Figure for blind denoising diffusion models comparing with standard diffusion models" loading="lazy">
<h3>Denoising diffusion models without noise-conditioning</h3>
<div class="research-question">Under what conditions we can remove noise conditioning from diffusion models? Can noise conditioning actually increase the sampling error?</div>
</a>
<a class="research-card" href="/research/learning-normalized-image-density-rather-than-the-score/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/diffusing_barrier_decorated.png" alt="Figure for Learning normalized image density rather than the score" loading="lazy">
<h3>Learning normalized image density rather than the score</h3>
<div class="research-question">Can we learn normalized image probabilities directly instead of only their score?</div>
</a>  
</div>
</section>

<section class="research-theme">
<h2><span class="emphasis-text">Model Understanding and Evaluation</span></h2>
<div class="research-grid">
<a class="research-card" href="/research/generalization-in-diffusion-models/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/transition_mem_gen.png" alt="Figure for Generalization in diffusion models" loading="lazy">
<h3>Generalization in diffusion models</h3>
<div class="research-question">How do diffusion models generalize beyond their training images?</div>
</a>
<a class="research-card" href="/research/denoising-is-a-soft-projection-on-an-adaptive-basis/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/svd_1.png" alt="Figure for Denoising is a soft projection on an adaptive basis" loading="lazy">
<h3>Denoising is a soft projection on an adaptive basis</h3>
<div class="research-question">What basis does a neural denoiser use to preserve image structure and remove noise?</div>
</a>
<a class="research-card" href="/research/dnn-denoisers-learn-geometry-adaptive-harmonic-bases-gahb/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/github_fig2.png" alt="Figure for DNN denoisers learn Geometry-adaptive harmonic bases (GAHB)" loading="lazy">
<h3>DNN denoisers learn Geometry-adaptive harmonic bases (GAHB)</h3>
<div class="research-question">What geometric harmonic patterns emerge inside a denoiser?</div>
</a>
<a class="research-card" href="/research/conditional-locality-of-image-densities/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/wavelet_decom.png" alt="Figure for Conditional locality of image densities" loading="lazy">
<h3>Conditional locality of image densities</h3>
<div class="research-question">Can multiscale conditional locality explain how U-Nets learn image densities?</div>
</a>
<a class="research-card" href="/research/unsupervised-representation-learning-via-denoising/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/reps.001.png" alt="Figure for Unsupervised representation learning via denoising" loading="lazy">
<h3>Unsupervised representation learning via denoising</h3>
<div class="research-question">What semantic representations emerge from unconditional denoising?</div>
</a>
</div>
</section>

<section class="research-theme">
<h2><span class="emphasis-text">Applications</span></h2>
<div class="research-grid">
<a class="research-card" href="/research/stochastic-solutions-to-linear-inverse-problems-using-diffusion-models/" target="_blank" rel="noopener noreferrer">
<img src="https://zahra-kadkhodaie.github.io/images/inverse_problems_fig.png" alt="Figure for inverse problems" loading="lazy">
<h3>Stochastic solutions to linear inverse problems using diffusion models</h3>
<div class="research-question">A conditional sampling algorithm for solving any linear inverse problems using blind diffusion models</div>
</a>
<a class="research-card" href="/research/learning-optimal-linear-measurements-for-a-prior-embeded-in-a-denoiser/" target="_blank" rel="noopener noreferrer">
<span class="research-card-placeholder">Project summary</span>
<h3>Learning optimal linear measurements for a prior embeded in a denoiser</h3>
<div class="research-question">Given a limited budget, what are the best linear measurements for reconstructing an image under a learned density of a diffusion model?</div>
</a>
<a class="research-card" href="/research/guided-sampling-from-a-texture-density-model/" target="_blank" rel="noopener noreferrer">
<span class="research-card-placeholder">Project summary</span>
<h3>Feature-guided score diffusion for sampling conditional densities</h3>
<div class="research-question">We use the representation of a diffusion model to guide its own sampling</div>
</a>
<a class="research-card" href="/research/A-generative-diffusion-model-reveals-V2s-representation-of-natural-images/" target="_blank" rel="noopener noreferrer">
<span class="research-card-placeholder">Project summary</span>
<h3>A generative diffusion model reveals V2’s representation of natural images</h3>
<div class="research-question">How to generate targeted stimuli to study V2 neurons?</div>
</a>  
</div>
</section>
