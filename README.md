# SVD Generation

Build a 28 × 28 image in 12 rank-one updates with Flow Matching or a conditional VAE.

[Interactive demo](https://levandox.com/svd) · [Training and experiments](docs/experiments.md)

![Flow and VAE generating all ten Fashion-MNIST classes in strict and free modes](docs/fashion.gif)

*Class match is the share of 5,120 samples per model that a separate classifier assigned to the requested class.*

## Generate

Use Python 3.10+ in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m svdgen.sample --family flow --model free --count 10
```

This generates a 10 × 10 grid. Open `samples/fashion/flow/free/samples.gif`. Fashion-MNIST weights download on first use and are verified with SHA-256.

```bash
python -m svdgen.sample --family vae --class-id 8
```

Class 8 generates bags. Change the class ID to sample another category.

## One step

Given the class, current image, step and previous weight, the model turns a fresh random vector into a weight σ and two unit vectors u and v.

$$A_k = A_{k-1} + \sigma_k u_k v_k^\top$$

![A seven takes shape as each signed rank-one update is added to the previous image](docs/digit.gif)

**Strict SVD** decreases σ and keeps each set of directions orthogonal. **Free** allows larger weights and repeated directions.
