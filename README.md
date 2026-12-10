# TinyML-0

## Integer Inference in Fully Connected Layers

**TinyML-0: TinyML from First Principles**

> Training with Scikit-learn, inference with linear algebra!  
> Math is our friend!

TinyML-0 is an educational project for undergraduate students to understand and implement machine learning inference on inexpensive microcontrollers. It connects the mathematics of fully connected layers with integer arithmetic, post-training quantization (PTQ), and practical embedded implementation on an ESP32.

Models are trained on a PC using Scikit-learn. Their quantized parameters are exported as C/C++ header files, and inference is implemented explicitly using elementary mathematical functions. No embedded machine learning framework is required.

## Interactive learning material

**[Open the TinyML-0 interactive learning website](https://auralius.github.io/TinyML-0/)**

The website provides mathematical derivations, interactive numerical experiments, laboratory instructions, and a downloadable Beamer reference. The material is organized into topics rather than a fixed seminar schedule:

- **Topic 1 — Mathematical Foundations and Linear Classifiers:** linear algebra, neurons, quantization, dequantization, quantization error, integer accumulation, requantization, linear SVM, and embedded deployment.
- **Topic 2 — Multilayer Neural Networks and Embedded Inference:** ReLU, MLP training, layer-wise PTQ, multilayer firmware, MNIST preprocessing, and experimental evaluation.

The `main` branch contains the software implementation. The `ghpage` branch contains the learning website. GitHub Pages should be configured to publish from `ghpage` at `/ (root)`.

## Mathematical foundation

A fully connected layer with $n_x$ inputs, $n_n$ neurons, and $n_y=n_n$ outputs is described by

$$
\mathbf{y}=\mathbf{W}\mathbf{x}+\mathbf{b}.
$$

Here $\mathbf{W}\in\mathbb{R}^{n_n\times n_x}$, $\mathbf{x}\in\mathbb{R}^{n_x\times 1}$, and $\mathbf{b},\mathbf{y}\in\mathbb{R}^{n_y\times 1}$.

Using symmetric, per-tensor quantization with zero point zero, the integer accumulation and Q31 requantization are

$$
\mathbf{a}=\mathbf{W}_q\mathbf{x}_q+\mathbf{b}_q,
$$

$$
\mathbf{y}_q=\operatorname{sat}_8\left(R\left(\frac{M\mathbf{a}}{2^{31-S}}\right)\right),
\qquad \frac{s_xs_w}{s_y}\approx\frac{M}{2^{31-S}}.
$$

The PC calculates the quantization scales and integer multiplier $M$ and shift $S$. The firmware uses INT8 weights and activations, INT32 biases and accumulators, and an INT64 intermediate product for requantization. Rounding is to the nearest integer with ties away from zero. Weights use the range [-127, 127]; signed activations use [-128, 127]. Hidden layers apply ReLU and pass their output directly to the next layer at the shared activation scale.

For classification, the final INT32 accumulators may be compared directly using `argmax()` because all classes share a positive scale. INT8 outputs are also computed for comparison.

## Workflow

```mermaid
flowchart TD
    A[MNIST dataset] --> B[Scikit-learn training]
    B --> C[Extract weights and biases]
    C --> D[Calibration and PTQ]
    D --> E[Python integer reference]
    E --> F[Export layer headers and golden vectors]
    F --> G[Native C++ verification]
    G --> H[ESP32 inference]
    I[Python handwriting GUI] <-->|USB serial| H
```

The GUI crops the drawing, resizes it with preserved aspect ratio to fit a 20 × 20 bounding box, places it in a 28 × 28 image, and aligns its intensity-weighted center of mass to (13.5, 13.5). The image is flattened in row-major order and quantized to 784 INT8 values. The ESP32 performs inference and returns the final INT32 accumulators, INT8 scores, predictions and inference latency. The GUI can optionally compare these outputs with the Python integer reference.

## Experimental results

Software baseline: **v0.0.4**. Accuracy is measured on the official 10,000-image MNIST test set; parameter sizes include weights and biases only.

| Metric | Linear SVM | MLP-1 | MLP-2 (optional) |
| --- | ---: | ---: | ---: |
| Topology | 784 → 10 | 784 → 32 → 10 | 784 → 64 → 32 → 10 |
| Floating-point accuracy | 91.76% | 96.82% | 97.44% |
| Final INT32 accuracy | 91.73% | 96.77% | 97.45% |
| Final INT8 accuracy | 91.48% | 96.65% | 97.43% |
| Parameter storage | 7,880 B | 25,576 B | 52,968 B |
| MACs per inference | 7,840 | 25,408 | 52,544 |
| Mean ESP32 inference latency | 0.611 ms | 3.515 ms | |

The SVM and MLP-1 are the validated core laboratory models. MLP-2 is an optional extension with host-side accuracy results; its hardware parity and latency remain unverified. Inference timings exclude serial communication and preprocessing. Golden-vector parity tests compare integer values, not just predicted classes; parity does not imply classification correctness.

## Getting started

Requirements: Python with NumPy, Scikit-learn, Matplotlib, Pillow, PySerial and Tkinter; a C++11 compiler (`g++` for the examples); PlatformIO; and a classic ESP32 DevKit with a USB data cable. Run the following commands from the directory containing `quantization.py` and `firmware/` (the `ptq/` directory if the source is organized that way).

```bash
python -m pip install numpy scikit-learn matplotlib pillow pyserial
```

Install Tkinter separately if necessary (for example, `conda install tk` in a Conda environment). PlatformIO must be available on the command line or through VS Code.

### 1. Quantization experiments

```bash
python demo.py
python -m unittest -v
python test_cpp.py
python -m unittest discover -s gui -v
```

### 2. Train and export a linear SVM

```bash
python train_mnist_svm.py
python export_mnist.py
```

The first training run downloads MNIST from OpenML. Of the original 60,000 training images, 55,000 are used for training and 5,000 for calibration. The official test set is reserved for evaluation. Preserve `mnist_svm_results/` to reuse the trained model and golden vectors without retraining.

### 3. Verify native C++ inference

```bash
g++ -std=c++11 -O2 -Ifirmware/include host_check.cpp -o host_check
./host_check
```

Expected result: `C++ golden parity: 20/20`.

### 4. Deploy to the ESP32

```bash
cd firmware
pio run -t upload
pio device monitor
```

The firmware uses the `esp32dev` PlatformIO target with Arduino and a serial baud rate of 115200. It runs the golden vectors at startup and reports parity and mean inference time. Press EN/reset if startup output was missed.

### 5. Interactive handwriting recognition

Close the serial monitor before starting the GUI. From the source directory:

```bash
python gui/mnist_draw.py
```

Select the serial port, connect, allow the startup test to finish, draw a digit, and select **Recognize on ESP32**. Enable Python integer reference verification to check numerical parity for your drawing.

### 6. Train and deploy an MLP

```bash
python train_mnist_mlp.py --hidden 32
python export_mlp.py --model-dir mnist_mlp_32_results
g++ -std=c++11 -O2 -Ifirmware/include host_check.cpp -o host_check
./host_check
cd firmware
pio run -t upload
cd ..
python gui/mnist_draw.py --model mnist_mlp_32_results/mnist_mlp.npz
```

The same trainer supports `--hidden 64 32` for an optional deeper network. Use its corresponding results directory when exporting and starting the GUI. **Exporting a model does not flash it:** always rebuild and upload after changing models. The GUI NPZ must match the active firmware. To restore the SVM, run `python export_mnist.py` and reflash.

## Minimal inference library

The C++ mathematical library consists of standalone headers. For a two-layer MLP, inference is expressed directly as:

```cpp
// Hidden layer: 784 -> 32
matmul(L1_W, x, scratch, L1_NY, L1_NX, 1);
matadd(scratch, L1_B, L1_NY);
requant(scratch, h1, L1_M, L1_S, L1_NY);
relu(h1, L1_NY);

// Output layer: 32 -> 10
matmul(L2_W, h1, acc, L2_NY, L2_NX, 1);
matadd(acc, L2_B, L2_NY);
requant(acc, y, L2_M, L2_S, L2_NY);
```

The generic Python exporter `export_to_h("layer1.h", Wd, bd, params, prefix="L1")` writes a self-contained parameter header for one layer. Each model export generates the active `experiment.h` and `golden.h` as well as the individual `layerN.h` files. The generated inference sequence is explicit and readable, rather than interpreted by a graph runtime.

## Source organization

```text
<source directory>/
├── quantization.py       # Quantization, dequantization and Q31 reference
├── demo.py               # Numerical example
├── exporter.py           # Generic layer header exporter
├── train_mnist_svm.py    # Linear SVM training and PTQ
├── train_mnist_mlp.py    # Configurable MLP training and PTQ
├── mlp.py                # Multilayer reference and calibration
├── export_mnist.py       # SVM deployment headers
├── export_mlp.py         # MLP deployment headers
├── host_check.cpp        # Native golden-vector verification
├── test_quantization.py
├── test_cpp.py
├── test_mlp.py
├── firmware/
│   ├── platformio.ini
│   ├── include/
│   │   ├── matrix.h
│   │   ├── quantization.h
│   │   ├── activation.h
│   │   └── experiment.h
│   └── src/main.cpp
└── gui/
    ├── mnist_draw.py
    ├── mnist_preprocess.py
    ├── serial_interface.py
    └── test_gui.py
```

## Educational principles

- Explain the mathematics before using its implementation.
- Keep training and inference separate.
- Move quantization and export complexity to the PC.
- Use explicit integer operations and predictable static-size buffers on the MCU.
- Verify numerical parity before benchmarking accuracy and latency.
- Preserve simple implementations for teaching rather than hiding operations behind an inference framework.

TinyML-0 is intended for educational use. The core scope is fully connected networks and PTQ; convolutional networks, quantization-aware training and advanced kernel optimization are outside the required material.

---

**Training with Scikit-learn, inference with linear algebra! Math is our friend!**
