# Program 3 — AG News classification with multi-kernel CNNs

This lab compares a mean-pooled word embedding classifier with a multi-kernel 1D CNN and evaluates learned sigmoid gates through a controlled ablation.

## Dataset and preprocessing

[AG News on Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news) provides 120,000 training articles and 7,600 test articles labeled World, Sports, Business, and Sci/Tech. The program downloads a pinned revision using Hugging Face Datasets. A stratified 90/10 split with seed 42 yields 108,000 training and 12,000 validation articles. Final evaluation uses all 7,600 examples from the official test split.

The tokenizer lowercases the text and splits it into word-character runs and individual punctuation tokens. The vocabulary contains up to 19,998 tokens ranked by training frequency, with alphabetical tie-breaking. ID 0 is padding and ID 1 is unknown. Each article is truncated to its first 48 tokens or right-padded to length 48. The demo uses the same encoder and the vocabulary stored in the checkpoint.

## Models

Let $E_t$ be the trainable embedding at position $t$, and $m_t=1$ for a real token and $0$ for padding.

- **Mean embedding.** Pool with $z=\sum_t m_t E_t / \max(1,\sum_t m_t)$. Apply dropout and a linear layer to produce four logits.
- **Multi-kernel CNN.** For each width $k\in\{3,4,5\}$, compute $H_k=\mathrm{ReLU}(W_k * E + b_k)$, where $*$ is the Conv1D operation. Take the maximum of each channel across time. Fully padded windows contribute zero. Concatenate the three pooled vectors, apply dropout, then use a four-logit linear classifier.
- **Gated CNN.** The student-designed extension adds a same-width convolution per branch. Compute $G_k=\sigma(V_k * E + c_k)$ and pool $H_k\odot G_k$. The gate assigns each window and channel a learned weight between zero and one before max pooling.

## Training and ablation

All three models use 32-dimensional embeddings, dropout 0.3, cross-entropy, and AdamW with learning rate 0.003. Both CNNs use 24 channels per kernel. Their corresponding shared weights start identically, and both see the same shuffled batches with the same training seed. The gate convolutions account for the difference in parameter count. Training uses four epochs and batches of 256. The lowest validation loss selects each checkpoint before test evaluation. The training times include validation passes and checkpoint writes.

## Full-data results

Measured with PyTorch 2.8.0+cpu on an Intel Core i5-13420H using four CPU threads. All scores use the official 7,600-article test split.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Trainable parameters | Training (s) | Best epoch | Best validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean embedding | 91.026% | 91.001% | 91.026% | 91.008% | 640,132 | 28.40 | 4 | 0.2693 |
| Multi-kernel CNN | 90.579% | 90.577% | 90.579% | 90.562% | 649,580 | 105.73 | 4 | 0.2766 |
| Gated CNN | 90.592% | 90.589% | 90.592% | 90.575% | 658,868 | 157.80 | 4 | 0.2708 |

Gating increased test accuracy and macro F1 by 0.013 percentage points each. The accuracy difference corresponds to one more correct prediction on 7,600 articles. Gating added 9,288 trainable parameters and 52.07 seconds of training time. The mean embedding model achieved the highest test accuracy and macro F1 and trained fastest.

The experiment uses one seed. The ablation measures the effect of adding these gate layers under this training configuration, including their additional parameters.

## Run locally

From the repository root in PowerShell with Python 3.11:

```powershell
py -3.11 -m venv Program3/.venv
Program3/.venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
Program3/.venv/Scripts/python.exe -m pip install -r Program3/requirements.txt
Program3/.venv/Scripts/python.exe Program3/test_program3.py
Program3/.venv/Scripts/python.exe Program3/program3.py --smoke
Program3/.venv/Scripts/python.exe Program3/program3.py
Program3/.venv/Scripts/python.exe Program3/demo.py "Central bank cuts interest rates" "Team wins the league final"
```

The first PyTorch install command selects the CPU wheel. For a compatible CUDA machine, install the matching CUDA wheel of PyTorch 2.8.0 in that step. The trainer selects CUDA when available and otherwise selects CPU. Use `--device cpu` to force CPU. Smoke mode runs one epoch on 256 training, 64 validation, and 64 test examples and writes to `results/smoke/`. The demo selects the gated model by default. Use `--model baseline` or `--model cnn` to load another model.

## Outputs

| Path inside `results/` | Contents |
| --- | --- |
| `summary.json` | Run settings, split sizes, learning histories, test metrics, per-class classification reports, confusion matrices and ablation deltas |
| `comparison.csv` | One row per model with test metrics, trainable parameter counts, timing and checkpoint selection |
| `learning_curves.png` | Training and validation loss and accuracy |
| `model_comparison.png` | Test accuracy and macro precision, recall and F1 |
| `gating_ablation.png` | Test comparison of the CNN with and without gating |
| `confusion_matrices.png` | Test class counts with true labels on rows and predictions on columns |
| `checkpoints/*.pt` | Local validation-selected models and vocabularies used by the demo |

## Viva questions

1. **Why mask padding in the baseline?** Padding would increase the mean's denominator and shrink representations of short articles.
2. **Why use three kernel widths?** Filters can extract local patterns over three, four, or five token positions.
3. **Where does the gate act?** It scales each activated convolutional feature before temporal max pooling, so it can change which window is selected.
4. **How is the best checkpoint chosen?** Choose the epoch with the lowest validation loss, then evaluate that checkpoint on the official test split.
5. **How is macro F1 computed?** Compute F1 separately for each class and average the four class scores equally.
