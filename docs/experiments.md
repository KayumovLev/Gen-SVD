# Experiments

Run commands from the repository root. Python uses CUDA when available and otherwise runs on CPU.

## Training

```bash
python -m svdgen.train --dataset mnist --family flow --model strict
python -m svdgen.sample --dataset mnist --family flow --class-id 7 --prefix 2
```

The second command fixes the first two terms of a test digit and generates the remaining ten. Use `--prefix 0` to start from a blank image. Local checkpoints in `runs/<dataset>/` take precedence over downloaded weights.

| Family | Random input per term | Training objective |
| --- | --- | --- |
| `flow` | 57 noise values | Velocity MSE on a straight path from noise to the target |
| `vae` | 16 latent values | Rank-one reconstruction, factor loss and KL penalty |
| `split` | 1 for σ, 8 for u, 8 for v | Same VAE loss with separate encoders and decoders |

Training uses exact SVD prefixes from real images. Generation uses the model's own prefixes. Strict mode predicts the ratio to the preceding weight after step one. Free mode predicts each weight independently of the ordering constraint.

## Sampling and edits

```bash
python -m svdgen.sample --family flow --fast --seed 42
python -m svdgen.edit --family vae --class-id 8 --term 1 --axis 2
```

The fast Flow solver uses 48 velocity evaluations across 12 terms. Euler uses 288. Both cover the full time interval for each term.

In `samples/edit/edit.png`, the top row replaces one term. The bottom row also regenerates all later terms with their original random inputs. Columns move one coordinate from −2 to +2 around the same initial value.

Split VAE axes are one-based. Axis 1 controls σ, axes 2–9 control u and axes 10–17 control v. To edit a real example, train a VAE locally and pass `--real` to the editor.

## Evaluation

```bash
python -m svdgen.data --dataset fashion
python -m svdgen.evaluate --dataset fashion --family flow
python -m unittest -q
```

The first command trains a separate image classifier. Evaluation compares both modes at 0, 1, 2, 4 and 8 fixed terms. It saves class match, diversity, nearest training image distance and SVD recovery error in `runs/fashion/flow_metrics.json`. Class match measures recognizability. The reference classifier scored 92.01% on real Fashion-MNIST test images.

## Pretrained weights

Pretrained inference weights are available for both Fashion-MNIST Flow and VAE modes. MNIST, split VAEs and VAE encoders require local training.
