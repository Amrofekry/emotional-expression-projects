## Overview

![Figure @fig-pipeline. The complete pipeline, from the video clips to the demo.](figures/01_pipeline.png){width=100%}

| Stage | What is done | Why |
|---|---|---|
| Acquisition | Download 7,442 clips, check each file against its published checksum | Damaged files are noticed at once |
| Cleaning | Remove the four clips that the authors list as damaged | They have no usable face or sound |
| Face detection | MTCNN [25] finds the face and both eyes in five frames per clip | The background must not matter |
| Alignment | Rotate, scale and shift so that the eyes are always at the same place, 128 × 128 pixels | Head tilt and distance are removed |
| Splitting | Whole actors go to training, validation or test | The model cannot succeed by recognising a person |
| Augmentation | Random flip, rotation, zoom, shift, light, contrast, colour strength and one hidden patch, in training only | More variety from the same clips |
| Training | One randomly chosen frame of each clip per epoch | Neighbouring frames are nearly copies |
| Selection | Best validation epoch; then learning rate; then weight decay | The test set plays no part in any choice |
| Test | One final run on 18 unseen actors | An honest estimate |

: Table @tab-stages. Stages of the pipeline.

![Figure @fig-steps. Preprocessing of one training clip: detected eyes, aligned face, network input and four random training variants.](figures/04_preprocessing.png){width=100%}

## Models and why they were chosen

| Model | Role | Weights | Multiply-adds per face |
|---|---|---|---|
| HOG + linear classifier [15] | Classical baseline, no deep learning | 1,206 after reduction to 200 components | – |
| Small CNN | Deep baseline from random weights | 0.66 million | 366 million |
| MobileNetV3-Large [18] | Pretrained, made for speed | 4.2 million | 59 million |
| ResNet-18 [17] | Pretrained, widely used reference | 11.2 million | 485 million |
| EfficientNet-B0 [19] | Pretrained, accurate for its size | 4.0 million | 106 million |

: Table @tab-models. Models compared, with an input of 112 × 112 pixels.

A Vision Transformer [20] was considered and left out. Such models profit from very large training sets; 4,826 clips and a processor without a graphics card do not suit them.

![Figure @fig-networks. Architecture of the four networks. All end in six probabilities.](figures/05_networks.png){width=100%}

## Mathematics

**Convolution and residual block.** A convolution with kernel $K$ computes $(x * K)_{ij} = \sum_{m,n} x_{i+m,\,j+n} K_{mn}$ for every position. A residual block adds its input to its output,

$$ y = F(x; W) + x , $$

so the block only has to learn a correction, and gradients pass through the sum unchanged.

**Depthwise separable convolution.** For $M$ input channels, $N$ output channels and a $k \times k$ kernel, an ordinary convolution needs $k^2 M N$ multiplications per position. Splitting it into one filter per channel and a $1 \times 1$ mixing step needs $k^2 M + M N$, a factor of

$$ \frac{k^2 M + M N}{k^2 M N} = \frac{1}{N} + \frac{1}{k^2} . $$

This is why MobileNetV3 and EfficientNet need few operations.

**Output and loss.** The network gives six scores $z$, which softmax turns into probabilities $p_c = e^{z_c} / \sum_j e^{z_j}$. The loss for one image with label $y$ is cross-entropy with class weights $w$ and label smoothing $\varepsilon = 0.1$:

$$ L = - \sum_{c=1}^{6} w_c \, q_c \log p_c , \qquad q_c = (1-\varepsilon)\,[c = y] + \frac{\varepsilon}{6} , \qquad w_c = \frac{n}{6\, n_c} . $$

The weights balance the slightly smaller neutral class. Smoothing keeps the network from becoming certain about ambiguous faces.

**Optimiser.** AdamW [21] keeps running averages of the gradient $g$ and its square, $m$ and $v$, and separates weight decay $\lambda$ from the gradient step:

$$ \theta_{t+1} = \theta_t - \eta_t \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_t \right) . $$

The learning rate $\eta_t$ follows a one-cycle plan [22]: it rises during the first 15% of the steps and then falls to almost zero.

**Main score.** Balanced accuracy is the mean of the six recalls, $\text{BA} = \frac{1}{6} \sum_c \text{TP}_c / n_c$. Guessing gives 1/6 = 16.7%, whatever the class sizes.

**Uncertainty.** Images of one actor are not independent. The 95% interval therefore comes from resampling the 18 test **actors** with replacement 2,000 times. Two models are compared by the difference of their scores on the same resampled actors.

## Implementation

The code is written in Python with PyTorch, OpenCV, scikit-learn, NumPy, pandas and Matplotlib. The augmentation is a short PyTorch function that treats a whole batch at once, so no separate augmentation library is needed. The face detector is the MTCNN of the facenet-pytorch package (MIT licence); its weights are included. Everything runs on a processor; no graphics card is needed.

| Setting | Value |
|---|---|
| Batch size | 32 |
| Epochs | 10 with ImageNet weights, 20 from random weights |
| Starting learning rate and weight decay | 0.0003 and 0.05 |
| Gradient clipping | Norm 1.0 |
| Dropout | 0.3 (ResNet-18 and small CNN), 0.2 (others) |
| Random seeds | Fixed; the final recipe is trained with three |
| Hardware | 4 processor cores at 2.8 GHz, 15 GB memory |

: Table @tab-settings. Training settings.
