# Layer-wise elastic weight consolidation

**Paper:** [Layer-wise elastic weight consolidation with fine-tuning (PDF)](paper/layer-wise-ewc.pdf)
Obinna Asinugo and Eric Eaton, Department of Computer Science, University of Pennsylvania (GRASP Lab), 2017 to 2018.
The LaTeX source and figures are in [`paper/source`](paper/source).

## In plain English

When a neural network learns a new task, it tends to forget the old one. This is called
*catastrophic forgetting*. Elastic weight consolidation (EWC) protects the weights that
mattered most for the old task by making them harder to change.

This project asks a narrower question: **what if you protect only some layers?** Early layers
learn general features (edges, shapes) that help with almost any task, while later layers
learn features specific to one task. Picking the right layers could let a network keep what it
knows while still learning new things quickly.

## Key results (permuted MNIST, 4-layer CNN)

- **EWC on the convolutional layers only** (fully connected layers retrained from scratch) gave
  the biggest boost on the new task, 13 to 16% better than the baseline, but the old task
  collapsed (accuracy fell from about 91% to 14%).
- **EWC on all layers** gave up to a 4.2% boost on the new task and cut forgetting by about 20%.
  With the strongest penalty, old-task accuracy fell only from 90% to 80%, against 90% to 60%
  without EWC.
- **Main lesson:** the same weights that protect old knowledge can also help a network learn the
  next task. There is a trade-off between learning the new task fast and remembering the old one,
  and the penalty on each layer controls it.

## Abstract

In this paper, we aim to automatically determine which layers should be transferred by
penalizing weight movements by their importance as measured by the Fisher information.
*Layer-wise elastic weight consolidation* imposes a layer-dependent elastic weight penalty,
λ<sub>l</sub>, on each layer of a deep convolutional neural network. In general, we expect a
penalty of zero on the fully connected layers and a monotonic increase towards the feature
input layer. Preliminary results show that layer-wise elastic weight consolidation not only
selects the optimal weights for mitigating catastrophic interference but also those weights
that will boost forward-transfer performance. Such results may have interesting implications
for the domains of transfer, multi-task, and lifelong learning.

## Code

This project focuses on transfer learning. More specifically, we would like to explore the effects of applying an elastic weight penalty to a subset of layers in a convolutional neural network (CNN), otherwise known as layer-wise elastic weight consolidation. We hypothesize that such a technique may provide a boost in forward-transfer performance, while also mitigating the effects of catastrophic interference. 

### Transfer between Permuted MNIST 

This module focuses on transfer learning within MNIST. Please see the `sequential` directory for more details. 

### Transfer from ImageNet to CIFAR  

This module focuses on transfer learning from ImageNet to CIFAR. This module is currently incomplete, but there is a working Keras + Tensorflow implementation, which you can find [here](https://github.com/asinugobi/layerwise_ewc). **NOTE: This module is incomplete** 

## Building the paper

```
cd paper/source
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
