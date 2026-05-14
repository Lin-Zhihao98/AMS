# Action Manifold Smoothing

Official PyTorch implementation of **Action Manifold Smoothing (AMS)** for high-dimensional model-free reinforcement learning.![AMS](/home/h/Documents/AMS/AMS.png)

AMS addresses a core instability in continuous control: standard Bellman targets evaluate the critic at a single action point, which can make learning highly sensitive to local spikes, pits, and extrapolation errors in the Q-function. Instead of treating the Q-function as a lookup table to memorize, AMS treats it as a landscape to smooth.

## Core Idea

In standard actor-critic methods, the TD target is usually computed from a pointwise value estimate,

$$
Q(s', \mu(s')).
$$
AMS replaces this point estimate with a local neighborhood average around the target action:

$$
Q_{\mathrm{AMS}}(s') =
\frac{1}{2K}
\sum_{k=1}^{K}
\left[
Q(s', \mu(s') + \epsilon u_k)
+
Q(s', \mu(s') - \epsilon u_k)
\right],
$$
where \(u_k\) are local perturbation directions and \(\epsilon\) controls the neighborhood radius.

This symmetric neighborhood target suppresses local irregularities while preserving the dominant value trend. In practice, AMS acts as a geometric low-pass filter on the Bellman backup.

## Conceptual View

AMS is motivated by a Lipschitz pathway perspective: instability arises when small perturbations are amplified through the action-value learning pipeline,

$$
\pi \xrightarrow{L_1} a
\xrightarrow{L_2} s'
\xrightarrow{L_3} Q(s',a')
\xrightarrow{L_4} y .
$$
Each stage contributes a local amplification factor:

- $L_1$: action parameterization geometry;
- \($L_2$\): environment dynamics sensitivity;
- \($L_3$\): Q-network curvature;
- \($L_4$\): TD target computation stability.

Different stabilization methods control different parts of this pathway. AMS mainly acts on the critic-side Bellman backup by smoothing the local Q-landscape around the target action, thereby reducing instability from \(L_3\) and \(L_4\).

## Where AMS Fits

| Method           | Main target          | Mechanism                    | Stage             |
| ---------------- | -------------------- | ---------------------------- | ----------------- |
| SAC entropy      | Policy distribution  | Entropy regularization       | \($L_1$\)         |
| TD3 smoothing    | Target action        | Noise injection              | \($L_1$\)         |
| DrQ              | State representation | Data augmentation            | \($L_2$\)         |
| Dreamer          | Dynamics model       | Latent rollout               | \($L_2$\)         |
| LayerNorm critic | Q-network            | Activation normalization     | \($L_3$\)         |
| BatchNorm critic | Q-network            | Batchnorm (CrossQ/XQC)       | \($L_3$\)         |
| Target network   | TD target            | Polyak averaging             | \($L_4$\)         |
| Clipped double Q | TD target            | Conservative target estimate | \($L_4$\)         |
| **AMS**          | **Q-landscape**      | **Neighborhood averaging**   | **\($L_{3,4}$\)** |

## Files

This repository contains three main implementations:

- `AMS_TD3.py`: AMS built on top of TD3.
- `AMS_SAC.py`: AMS built on top of SAC.
- `AMSV2_TD3.py`: AMS-V2 built on top of TD3.

## Installation

A minimal environment can be installed with:

```bash
pip install torch numpy gymnasium mujoco tensorboard tyro
