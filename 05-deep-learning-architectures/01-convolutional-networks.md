# Convolutional Networks

## Intuition

Part 4 built networks out of **fully-connected (dense) layers**: every input feature connects to every unit in the next layer, each connection carrying its own weight. That design works well when the input is a modest, unstructured feature vector — but images break it in two distinct ways. First, a raw image is a *lot* of numbers: even a small $28\times 28$ grayscale image is `784` pixels, and a realistic $224\times 224$ RGB photo is `150,528` numbers before any network even starts. Feeding that many inputs into a fully-connected layer means one weight per (input pixel, output unit) pair, and the parameter count explodes long before the network has learned anything about images specifically — Step 1 of the Math section below works this out precisely.

Second, and more fundamentally, a fully-connected layer treats every pixel as unrelated to its neighbors: it has no built-in notion that pixel `(10, 10)` is spatially close to pixel `(10, 11)`, or that "an edge" or "an eye" is a *local* pattern that can appear anywhere in the image. A fully-connected layer would have to independently *relearn* what an edge looks like at every possible location, using a completely separate set of weights for each — an enormous waste of both parameters and training data, since an edge detector that works in the top-left corner ought to work equally well in the bottom-right.

The **convolutional layer** fixes both problems with a single idea: instead of one full-image-sized weight matrix per output unit, use a small weight matrix (a **kernel** or **filter**, typically $3\times 3$ or $5\times 5$) that slides across every location in the image, applying the *same* weights everywhere. This is called **weight sharing**. Because the same small kernel is reused at every position, the network needs dramatically fewer parameters (the kernel's size, not the image's size), and whatever pattern the kernel learns to detect — an edge, a corner, a color blob — it detects at every location in the image simultaneously, for free. Stacking several such layers, interspersed with nonlinear activations and downsampling, lets a **Convolutional Neural Network (CNN)** build up from simple local patterns (edges) in its early layers to increasingly complex, spatially larger patterns (textures, object parts, whole objects) in its later layers — the architecture behind essentially every major image-recognition breakthrough since 2012 (AlexNet, VGG, ResNet, and the vision-processing front ends of many modern multimodal models).

## The Math

### Step 1: Why Fully-Connected Layers Don't Scale to Images

**Step 1a — set up a concrete comparison.** Take a modest $28\times 28\times 3$ RGB image (`2,352` input values after flattening) feeding a fully-connected hidden layer of `128` units. A dense layer needs one weight per (input, output) pair plus one bias per output unit: $params = (inputs \times  outputs) + outputs$.

**Step 1b — compute it.** $params = (2,352 \times  128) + 128 = 301,056 + 128 = 301,184$ parameters, for a *single* hidden layer, on a genuinely small image (verified below).

**Step 1c — scale up to a realistic photo.** A $224\times 224\times 3$ image (`150,528` values) feeding a `1,000`-unit layer needs $params = (150,528 \times  1,000) + 1,000 = 150,528,000 + 1,000 = 150,529,000$ — over 150 million parameters for one layer, before the network has done anything beyond a single linear transform of the raw pixels. This scales *linearly in the number of pixels times the number of output units*, so a bigger image or a wider layer makes it worse in both directions at once.

**Step 1d — compare to a convolutional layer over the same image.** A convolutional layer with $3\times 3$ kernels, `3` input channels (RGB), and `16` output channels (16 different learned feature detectors) needs $params = (kernel_{height} \times  kernel_{width} \times  in_{channels} \times  out_{channels}) + out_{channels} = (3 \times  3 \times  3 \times  16) + 16 = 432 + 16 = 448$ parameters — regardless of whether the image is $28\times 28$ or $2,240\times 2,240$, because the kernel slides across the image rather than having a separate weight for every pixel location. This is the central efficiency argument for convolution: the parameter count depends on the *kernel size and channel counts*, not the *image size*.

### Step 2: The Convolution Operation, Derived and Worked by Hand

**Step 2a — define the operation.** A 2D convolution slides a small kernel $\mathbf{K}$ (size $k_h \times  k_w$) over a larger input $\mathbf{X}$, and at each position, computes the sum of elementwise products between the kernel and the patch of $\mathbf{X}$ it currently overlaps — this per-position sum is one output value. (Strictly, this elementwise-multiply-and-sum operation is *cross-correlation*; deep learning frameworks and this book both call it "convolution" by convention, since the kernel's weights are learned rather than fixed, and the distinction — whether the kernel is flipped before sliding — makes no practical difference to a network that learns its own kernel either way.)

**Step 2b — set up a concrete example.** Take a $5\times 5$ input $\mathbf{X}$ and a $3\times 3$ kernel $\mathbf{K}$ (a simple vertical-edge detector: positive on the left column, zero in the middle, negative on the right):


$$
\mathbf{X} =                          \mathbf{K} =
 1  2  3  0  1                1  0 -1
 0  1  2  3  1                1  0 -1
 1  0  1  2  0                1  0 -1
 2  1  0  1  3
 0  2  1  0  1
$$


With stride `1` and no padding, the kernel can occupy `3` distinct row positions and `3` distinct column positions (a $5\times 5$ input minus a $3\times 3$ kernel leaves `2` positions of "slack" in each dimension, plus the starting position — $5 - 3 + 1 = 3$), so the output is $3\times 3$.

**Step 2c — compute the top-left output cell by hand.** The kernel's top-left corner sits at $\mathbf{X}$'s position `(0,0)`, covering the $3\times 3$ patch `[[1,2,3],[0,1,2],[1,0,1]]`. Elementwise multiply by $\mathbf{K} = [[1,0,-1],[1,0,-1],[1,0,-1]]$ and sum:


$$
(1\cdot 1 + 2\cdot 0 + 3\cdot (-1)) + (0\cdot 1 + 1\cdot 0 + 2\cdot (-1)) + (1\cdot 1 + 0\cdot 0 + 1\cdot (-1))
= (1 + 0 - 3) + (0 + 0 - 2) + (1 + 0 - 1)
= (-2) + (-2) + (0) = -4
$$


So the output's top-left cell is $-4$.

**Step 2d — slide one column right and compute the next cell.** The patch is now `[[2,3,0],[1,2,3],[0,1,2]]`:


$$
(2\cdot 1 + 3\cdot 0 + 0\cdot (-1)) + (1\cdot 1 + 2\cdot 0 + 3\cdot (-1)) + (0\cdot 1 + 1\cdot 0 + 2\cdot (-1))
= (2 + 0 + 0) + (1 + 0 - 3) + (0 + 0 - 2)
= 2 + (-2) + (-2) = -2
$$


**Step 2e — repeat this sliding-and-summing for every one of the 9 output positions.** Doing so (verified in code below) produces the full $3\times 3$ output:


$$
-4  -2   4
 0  -4  -1
 1   0  -2
$$


Every one of these `9` numbers is produced by the exact same two-step process as Steps 2c–2d: overlay the kernel at that position, multiply elementwise, sum. The kernel's weights ($+1, 0, -1$ in each row) never change; only *where* it is placed changes.

### Step 3: Stride and Padding

**Step 3a — the general output-size formula.** For an input of size `n`, a kernel of size $f$, stride $s$, and padding $p$ added to each side, the output size along that dimension is:


$$
output_{size} = floor((n - f + 2p) / s) + 1
$$


**Step 3b — stride, worked.** **Stride** controls how many positions the kernel moves between computations. Step 2 used stride `1` (move one cell at a time), giving $output = floor((5 - 3 + 0)/1) + 1 = 3$. Using stride `2` on the same $5\times 5$ input and $3\times 3$ kernel instead: $output = floor((5 - 3 + 0)/2) + 1 = floor(1) + 1 = 2$, a $2\times 2$ output. Concretely, sliding by `2` each time visits only positions `(0,0)`, `(0,2)`, `(2,0)`, `(2,2)`, skipping the in-between positions Step 2 computed — the top-left cell is still $-4$ (position `(0,0)`, identical patch to Step 2c), and the full $2\times 2$ result (verified below) is:


$$
-4   4
 1  -2
$$


Larger strides shrink the output faster and reduce computation, at the cost of coarser spatial resolution — a standard trade-off in CNN design.

**Step 3c — padding, worked.** **Padding** adds a border of zeros around the input before convolving, most often used to control output size (e.g., to keep it equal to the input size — "same" padding) or to let the kernel see near the image's edges as fully as its interior. Using padding $p=1$ (one ring of zeros around the $5\times 5$ input, making it effectively $7\times 7$) with stride `1`: $output = floor((5 - 3 + 2)/1) + 1 = floor(4) + 1 = 5$ — the output is now the *same size* as the original input. The full padded output (verified below):


$$
-3  -4   0   3   3
-3  -4  -2   4   5
-2   0  -4  -1   6
-3   1   0  -2   3
-3   1   2  -3   1
$$


The center $3\times 3$ block of this $5\times 5$ result exactly matches Step 2e's unpadded output ($-4,-2,4 / 0,-4,-1 / 1,0,-2$), because those interior positions see the same real pixels either way — padding only changes what happens *near the border*, by giving the kernel zeros to multiply against instead of simply having nowhere to go.

### Step 4: Pooling, Derived and Worked by Hand

**Step 4a — motivation.** Pooling **downsamples** a feature map — shrinking its spatial size while keeping the most important information — which reduces the amount of computation in later layers and adds a small amount of translation invariance (a feature detected slightly to the left or right after pooling still registers as "detected here," since pooling summarizes over a small neighborhood). Unlike convolution, pooling has no learned weights; it applies a fixed rule (max or average) over each patch.

**Step 4b — max pooling, worked.** Take a $4\times 4$ feature map and a $2\times 2$ pooling window with stride `2` (the standard configuration — non-overlapping windows):

```
1  3  2  4
5  6  1  2
1  2  0  1
3  4  2  1
```

**Step 4c — compute each output cell.** The top-left $2\times 2$ patch is `[[1,3],[5,6]]`; **max pooling** takes the largest value: $max(1,3,5,6) = 6$. The top-right patch `[[2,4],[1,2]]` gives $max = 4$. The bottom-left patch `[[1,2],[3,4]]` gives $max = 4$. The bottom-right patch `[[0,1],[2,1]]` gives $max = 2$. Assembling these four values into their positions gives the $2\times 2$ output:

```
6  4
4  2
```

**Step 4d — average pooling, worked on the same input.** **Average pooling** replaces "take the max" with "take the mean" over the same four patches: $mean(1,3,5,6) = 15/4 = 3.75$, $mean(2,4,1,2) = 9/4 = 2.25$, $mean(1,2,3,4) = 10/4 = 2.5$, $mean(0,1,2,1) = 4/4 = 1.0$, giving:

```
3.75  2.25
2.50  1.00
```

Max pooling tends to preserve the strongest activation in a region (useful when "was this feature present anywhere nearby?" matters most, as with detecting an edge or texture), while average pooling smooths a region (useful when the overall magnitude across the region matters, as in some later-stage summarization layers). Modern architectures more often use max pooling in early-to-middle layers and a **global average pool** (averaging an entire feature map down to one number per channel) right before the final classification layer.

### Step 5: A Typical CNN Architecture, Walked Through

**Step 5a — the repeating block.** A classic CNN (in the style of LeNet, AlexNet, or VGG) repeats a block of $[Conv \rightarrow  Activation \rightarrow  Pool]$ several times: a convolutional layer extracts local patterns (Step 2), a nonlinear activation such as ReLU ([Activation Functions](../04-neural-networks/03-activation-functions.md)) is applied elementwise so the network can represent nonlinear functions of those patterns, and a pooling layer (Step 4) shrinks the spatial size while keeping the number of channels (feature maps) the same or letting the next conv layer increase it.

**Step 5b — why depth builds up abstraction.** Each successive block operates on a smaller spatial grid but a larger number of channels, and — critically — each output pixel in a deeper layer is influenced by a progressively larger patch of the *original* input image (its **receptive field**), because it was computed from a patch of the previous layer's output, which was itself computed from a patch of the layer before that, compounding with depth. This is why early conv layers in a trained CNN typically learn to detect edges and colors (small receptive field, simple patterns), middle layers detect textures and simple shapes, and late layers detect object parts or whole objects (large receptive field, complex patterns) — depth builds a hierarchy of increasingly abstract, increasingly spatially-broad features automatically, without anyone hand-designing what each layer should detect.

**Step 5c — the head.** After several conv-activation-pool blocks, the resulting feature maps (now spatially small, e.g. $7\times 7$, but with many channels, e.g. `512`) are flattened into a vector and fed into one or more **fully-connected layers**, exactly like Part 4's MLPs, ending in an output layer sized for the task (e.g., `1,000` units with softmax for ImageNet classification). The convolutional layers act as a learned, spatially-aware feature extractor; the fully-connected layers at the end act as the classifier operating on those extracted features — the fully-connected layers Step 1 argued *against* using directly on raw pixels are perfectly reasonable once applied to a much smaller, already-informative set of extracted features instead.

## Where This Is Used in Machine Learning

CNNs are the default architecture for any input with spatial structure (2D images, video frames, and — with a 1D convolution — audio waveforms or even genomic sequences), and remain heavily used even in the transformer era: modern vision transformers (Part 5's next chapter, and Part 6) often still use a small convolutional "stem" to turn raw pixels into patch embeddings before attention takes over, and many production computer-vision systems (object detection, medical image segmentation, OCR, facial recognition) are built on CNN backbones like ResNet or EfficientNet chosen specifically for their strong accuracy-per-parameter and accuracy-per-FLOP trade-offs on real hardware. The weight-sharing argument from Step 1 — the same small set of parameters reused everywhere a pattern might appear — recurs throughout deep learning wherever an input has translation structure, and is the same intuition (applied to *sequence position* instead of *spatial position*) that motivates the recurrent networks of the next chapter and, later, the shared attention weights of the transformer.

## Diagrams

```mermaid
flowchart TD
    subgraph Input["5x5 input"]
        direction TB
        I1["Kernel position (0,0): patch [[1,2,3],[0,1,2],[1,0,1]] -> output -4"]
        I2["Kernel position (0,1): patch [[2,3,0],[1,2,3],[0,1,2]] -> output -2"]
        I3["...slides across all 9 positions..."]
        I4["Kernel position (2,2): last patch -> output -2"]
    end
    I1 --> I2 --> I3 --> I4
    I4 --> O["3x3 output feature map:
    -4 -2  4
     0 -4 -1
     1  0 -2"]
```

```mermaid
flowchart LR
    A["5x5 input, 3x3 kernel
    stride=1, pad=0
    -> output 3x3"] --> B["same input/kernel
    stride=2, pad=0
    -> output 2x2 (fewer positions visited)"]
    B --> C["same input/kernel
    stride=1, pad=1
    -> output 5x5 (padding restores original size)"]
```

```mermaid
flowchart LR
    X["Input image
    e.g. 224x224x3"] --> C1["Conv + ReLU
    (small kernels, weight-shared)"]
    C1 --> P1["Pool
    (downsample)"]
    P1 --> C2["Conv + ReLU
    (more channels, larger receptive field)"]
    C2 --> P2["Pool"]
    P2 --> C3["Conv + ReLU
    (further channels/depth)"]
    C3 --> P3["Pool / Global Avg Pool"]
    P3 --> F["Flatten"]
    F --> FC["Fully-connected layer(s)"]
    FC --> Out["Output
    (e.g. class scores)"]
```

## From-Scratch Implementation

2D convolution and max/average pooling implemented directly in NumPy, on the exact $5\times 5$ input, $3\times 3$ kernel, and $4\times 4$ feature map worked by hand above.

```python
import numpy as np


def conv2d(x, kernel, stride=1, padding=0):
    if padding > 0:
        x = np.pad(x, padding)
    H, W = x.shape
    kh, kw = kernel.shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            region = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(region * kernel)
    return out


def max_pool2d(x, size=2, stride=2):
    H, W = x.shape
    out_h = (H - size) // stride + 1
    out_w = (W - size) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            region = x[i * stride:i * stride + size, j * stride:j * stride + size]
            out[i, j] = np.max(region)
    return out


def avg_pool2d(x, size=2, stride=2):
    H, W = x.shape
    out_h = (H - size) // stride + 1
    out_w = (W - size) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            region = x[i * stride:i * stride + size, j * stride:j * stride + size]
            out[i, j] = np.mean(region)
    return out


x = np.array([
    [1, 2, 3, 0, 1],
    [0, 1, 2, 3, 1],
    [1, 0, 1, 2, 0],
    [2, 1, 0, 1, 3],
    [0, 2, 1, 0, 1],
], dtype=float)

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
], dtype=float)

print("stride=1, padding=0:\n", conv2d(x, kernel, stride=1, padding=0))
print("stride=2, padding=0:\n", conv2d(x, kernel, stride=2, padding=0))
print("stride=1, padding=1:\n", conv2d(x, kernel, stride=1, padding=1))

feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [1, 2, 0, 1],
    [3, 4, 2, 1],
], dtype=float)

print("max pool 2x2 stride 2:\n", max_pool2d(feature_map, size=2, stride=2))
print("avg pool 2x2 stride 2:\n", avg_pool2d(feature_map, size=2, stride=2))
```

Output:


$$
stride=1, padding=0:
 [[-4. -2.  4.]
 [ 0. -4. -1.]
 [ 1.  0. -2.]]
stride=2, padding=0:
 [[-4.  4.]
 [ 1. -2.]]
stride=1, padding=1:
 [[-3. -4.  0.  3.  3.]
 [-3. -4. -2.  4.  5.]
 [-2.  0. -4. -1.  6.]
 [-3.  1.  0. -2.  3.]
 [-3.  1.  2. -3.  1.]]
max pool 2x2 stride 2:
 [[6. 4.]
 [4. 2.]]
avg pool 2x2 stride 2:
 [[3.75 2.25]
 [2.5  1.  ]]
$$


Every number matches the hand-worked derivation in Steps 2–4 exactly.

## Library Implementation

The same input, kernel, and feature map processed with `torch.nn.Conv2d` and `torch.nn.MaxPool2d` / `torch.nn.AvgPool2d`, with the kernel weights forced to match the hand example exactly so the outputs can be compared number-for-number.

```python
import numpy as np
import torch
import torch.nn as nn

x = np.array([
    [1, 2, 3, 0, 1],
    [0, 1, 2, 3, 1],
    [1, 0, 1, 2, 0],
    [2, 1, 0, 1, 3],
    [0, 2, 1, 0, 1],
], dtype=np.float32)

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
], dtype=np.float32)

x_t = torch.from_numpy(x).reshape(1, 1, 5, 5)

conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=0, bias=False)
with torch.no_grad():
    conv.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)
print("Conv2d stride=1 padding=0:\n", conv(x_t).detach().numpy().squeeze())

conv_s2 = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=0, bias=False)
with torch.no_grad():
    conv_s2.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)
print("Conv2d stride=2 padding=0:\n", conv_s2(x_t).detach().numpy().squeeze())

conv_p1 = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False)
with torch.no_grad():
    conv_p1.weight[:] = torch.from_numpy(kernel).reshape(1, 1, 3, 3)
print("Conv2d stride=1 padding=1:\n", conv_p1(x_t).detach().numpy().squeeze())

feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [1, 2, 0, 1],
    [3, 4, 2, 1],
], dtype=np.float32)
fm_t = torch.from_numpy(feature_map).reshape(1, 1, 4, 4)

max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
print("MaxPool2d:\n", max_pool(fm_t).numpy().squeeze())
print("AvgPool2d:\n", avg_pool(fm_t).numpy().squeeze())
```

Output:


$$
Conv2d stride=1 padding=0:
 [[-4. -2.  4.]
 [ 0. -4. -1.]
 [ 1.  0. -2.]]
Conv2d stride=2 padding=0:
 [[-4.  4.]
 [ 1. -2.]]
Conv2d stride=1 padding=1:
 [[-3. -4.  0.  3.  3.]
 [-3. -4. -2.  4.  5.]
 [-2.  0. -4. -1.  6.]
 [-3.  1.  0. -2.  3.]
 [-3.  1.  2. -3.  1.]]
MaxPool2d:
 [[6. 4.]
 [4. 2.]]
AvgPool2d:
 [[3.75 2.25]
 [2.5  1.  ]]
$$


`torch.nn.Conv2d` and `torch.nn.MaxPool2d`/`AvgPool2d` reproduce the from-scratch NumPy results exactly, once their weights are pinned to match — confirming that PyTorch's convolution is the same sliding-window, elementwise-multiply-and-sum operation derived by hand in Step 2, just implemented with far more optimized (and GPU-capable) code underneath.

## Exercises

1. **Hand-compute a convolution output.** Given input $\mathbf{X} = [[2,0,1],[1,3,2],[0,1,1]]$ and kernel $\mathbf{K} = [[1,1],[0,-1]]$, compute the $2\times 2$ output for stride `1`, no padding, showing the elementwise-multiply-and-sum arithmetic for at least the top-left cell.
   **Answer:** Output size $= 3 - 2 + 1 = 2$, so a $2\times 2$ output. Top-left patch `[[2,0],[1,3]]`: $(2\cdot 1 + 0\cdot 1) + (1\cdot 0 + 3\cdot (-1)) = 2 + (-3) = -1$. Top-right patch `[[0,1],[3,2]]`: $(0\cdot 1+1\cdot 1)+(3\cdot 0+2\cdot (-1)) = 1 + (-2) = -1$. Bottom-left patch `[[1,3],[0,1]]`: $(1\cdot 1+3\cdot 1)+(0\cdot 0+1\cdot (-1)) = 4 - 1 = 3$. Bottom-right patch `[[3,2],[1,1]]`: $(3\cdot 1+2\cdot 1)+(1\cdot 0+1\cdot (-1)) = 5 - 1 = 4$. Full output: $[[-1,-1],[3,4]]$ (verified: `np.sum([[2,0],[1,3]]*[[1,1],[0,-1]]) = -1`, etc.).

2. **Parameter counting.** A convolutional layer takes a $32\times 32\times 3$ input, uses $5\times 5$ kernels, and produces `32` output channels. How many learnable parameters does this layer have (including one bias per output channel), and how does that compare to a fully-connected layer mapping the same $32\times 32\times 3$ input to a `32`-unit output?
   **Answer:** Conv: $(5\times 5\times 3\times 32) + 32 = 2,400 + 32 = 2,432$ parameters. Fully-connected: $(32\times 32\times 3 \times  32) + 32 = 3,072 \times  32 + 32 = 98,304 + 32 = 98,336$ parameters — roughly $40\times $ more, despite producing a much less spatially-rich output (32 numbers total vs. a $28\times 28\times 32$ grid of feature-map values), which is the parameter-efficiency argument from Step 1 applied to a slightly different comparison.

3. **Effect of stride and padding on output size.** For a $7\times 7$ input convolved with a $3\times 3$ kernel, compute the output size for (a) stride `1`, padding `0`; (b) stride `1`, padding `1`; (c) stride `2`, padding `0`.
   **Answer:** Using $output = floor((n - f + 2p)/s) + 1$: (a) $floor((7-3+0)/1)+1 = 5$. (b) $floor((7-3+2)/1)+1 = 7$ (padding `1` with a $3\times 3$ kernel exactly preserves size — the general "same padding" rule $p = (f-1)/2$ for odd $f$ and stride `1`). (c) $floor((7-3+0)/2)+1 = floor(2)+1 = 3$.

4. **Coding exercise.** Extend the $From-Scratch Implementation$ code with a second $3\times 3$ kernel $K2 = [[-1,-1,-1],[0,0,0],[1,1,1]]$ (a horizontal-edge detector), run it over the same $5\times 5$ input $\mathbf{x}$ with stride `1`, padding `0`, and print the result alongside the original vertical-edge kernel's output. Confirm the two outputs differ (since they detect different patterns) and report both.
   **Answer:** Running `conv2d(x, np.array([[-1,-1,-1],[0,0,0],[1,1,1]]), stride=1, padding=0)` on the same $\mathbf{x}$ gives $[[-4,-2,-1],[0,-4,-2],[1,0,-1]]$ (verified), which differs from the vertical-edge kernel's $[[-4,-2,4],[0,-4,-1],[1,0,-2]]$ in the last column at every row ($-1$ vs `4`, $-2$ vs $-1$, $-1$ vs $-2$) — confirming that different kernels extract different features from identical input, exactly as Step 5's "each channel is a different learned feature detector" claim requires.

## Key Takeaways

- Fully-connected layers scale as $(input size \times  output size)$ parameters, which explodes for images ($150M+$ parameters for one layer on a $224\times 224\times 3$ image feeding `1,000` units); convolution instead uses a small, position-independent kernel, cutting parameter count to $(kernel size \times  channels)$ regardless of image size.
- Convolution slides a small kernel over the input, computing an elementwise-multiply-and-sum at every position; a $5\times 5$ input with a $3\times 3$ kernel, stride `1`, no padding gives a $3\times 3$ output, verified by hand and in code to be $[[-4,-2,4],[0,-4,-1],[1,0,-2]]$.
- Stride controls how far the kernel moves between positions (larger stride → smaller, coarser output); padding adds a zero border, most often to keep the output the same size as the input ("same" padding).
- Pooling (max or average) downsamples a feature map with no learned weights, reducing computation and adding mild translation invariance; max and average pooling on the same $4\times 4$ map gave different but both easily hand-verifiable results.
- A typical CNN stacks $[Conv \rightarrow  Activation \rightarrow  Pool]$ blocks, growing the receptive field and feature abstraction with depth, then flattens into fully-connected layers for the final classification — combining the strengths of both layer types rather than using either alone.

## Further Reading

- **LeCun, Bottou, Bengio, and Haffner, "Gradient-Based Learning Applied to Document Recognition" (*Proceedings of the IEEE*, 1998)** — the original LeNet paper, the architecture that established the conv-pool-fully-connected pattern used in this chapter.
- **Krizhevsky, Sutskever, and Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (NeurIPS, 2012)** — AlexNet, the paper that triggered the deep learning boom in computer vision.
- **He, Zhang, Ren, and Sun, "Deep Residual Learning for Image Recognition" (CVPR, 2016)** — ResNet, introducing residual connections (previewed in [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md)) that let CNNs train reliably at far greater depth.
- **Stanford CS231n, "Convolutional Neural Networks for Visual Recognition" (course notes, cs231n.github.io)** — a thorough, visual treatment of convolution arithmetic, receptive fields, and CNN architecture design.
- **The PyTorch `torch.nn.Conv2d` documentation** (pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) — the exact parameter conventions (`stride`, `padding`, `dilation`, `groups`) used in the Library Implementation above.
