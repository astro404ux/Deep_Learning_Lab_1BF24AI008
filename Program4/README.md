# Program 4 — NumPy RNN for spoken-digit classification

## Aim

Implement a vanilla recurrent neural network (RNN) and its backpropagation through time (BPTT) by hand, verify the gradients with finite differences, and classify spoken digits from sequences of audio features.

## Dataset and MFCC preparation

The [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) contains 3,000 mono WAV recordings of English digits 0–9 from six speakers. The preparation script checks out [the pinned source revision](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1). Every speaker contributes 50 examples of each digit.

| Split | Speakers | Recordings |
| --- | --- | ---: |
| Train | George, Lucas, Theo, Yweweler | 2,000 |
| Validation | Nicolas | 500 |
| Test | Jackson | 500 |

The split is deterministic by speaker. Holding out speakers tests whether the classifier can generalize to a voice it has never heard during training. The result measures one held-out speaker.

Librosa loads mono audio at 8 kHz and extracts 13 mel-frequency cepstral coefficients (MFCCs) from 40 mel bands. The code trims the low-energy boundaries of each recording with librosa's 25 dB threshold, a 128-sample analysis frame, and a 32-sample trim hop. The MFCC FFT window is 256 samples (32 ms) and its hop is 160 samples (20 ms). The code center-crops sequences longer than 50 frames and right-pads shorter sequences with zeros, saving the valid length of each sequence. It standardizes each coefficient using the mean and standard deviation of valid, retained **training** frames and applies those same statistics to validation, test, and new WAV files. The prepared arrays, raw retained MFCCs, and split metadata are saved in `data/mfcc.npz`.

## Forward propagation

Each batch has shape batch × time × 13. The hidden state has 32 units and starts at zero. Let $m_t$ be 1 for a valid frame and 0 for padding. The mask is applied independently to each sample in the batch. Using row vectors, the recurrence is

$$
a_t=x_t W_{xh}+h_{t-1}W_{hh}+b_h,\quad
u_t=\tanh(a_t),\quad h_t=m_t u_t+(1-m_t)h_{t-1}.
$$

The output layer uses the final valid hidden state. Because padded steps copy the previous state, that state is also available at the last processed batch time step $T$.

$$
z=h_T W_{hy}+b_y,\quad
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\quad
L=-\frac{1}{B}\sum_{b=1}^{B}\log p_{b,y_b}.
$$

The ten logits correspond to digits 0–9. The implementation subtracts the largest logit before computing log-softmax for numerical stability. The parameter matrices have shapes $13\times32$, $32\times32$, and $32\times10$. Hidden and output biases have 32 and 10 elements.

## Backpropagation through time

With one-hot targets $Y$, the output derivative is $D_z=(p-Y)/B$. Then $\nabla W_{hy}=h_T^{\mathsf T}D_z$, $\nabla b_y=\sum_{\mathrm{batch}}D_z$, and the initial reverse hidden gradient is $D_{h_T}=D_z W_{hy}^{\mathsf T}$.

At each step in reverse order, apply the tanh derivative on the valid path and pass the incoming gradient straight through the padded path.

$$
D_{a_t}=m_t\odot D_{h_t}\odot(1-h_t^2),\quad
D_{h_{t-1}}=D_{a_t}W_{hh}^{\mathsf T}+(1-m_t)\odot D_{h_t}.
$$

Because the weights are shared across time, add $x_t^{\mathsf T}D_{a_t}$ to $\nabla W_{xh}$, $h_{t-1}^{\mathsf T}D_{a_t}$ to $\nabla W_{hh}$, and the batch sum of $D_{a_t}$ to $\nabla b_h$ at every step. All three contributions are zero for padded frames. Before Adam updates the weights, gradients are scaled together if their global L2 norm exceeds 5.

## Numerical gradient verification

A deterministic float64 network with two samples of lengths 4 and 2 checks every entry in all five parameter groups. For each parameter $\theta_i$, estimate the derivative as $[L(\theta_i+\epsilon)-L(\theta_i-\epsilon)]/(2\epsilon)$ with $\epsilon=10^{-5}$. The relative error is $\lVert g_{\mathrm{BPTT}}-g_{\mathrm{numeric}}\rVert_2/(\lVert g_{\mathrm{BPTT}}\rVert_2+\lVert g_{\mathrm{numeric}}\rVert_2)$ with a denominator floor of $10^{-12}$. Training requires each group to pass the $10^{-5}$ threshold.

| Parameter | Entries checked | Relative L2 error |
| --- | ---: | ---: |
| `Wxh` | 12 | 6.374e-11 |
| `Whh` | 16 | 1.041e-10 |
| `Why` | 12 | 2.392e-11 |
| `bh` | 4 | 2.539e-11 |
| `by` | 3 | 6.768e-11 |

## Training and measured results

Training used 32 hidden units, batch size 32, Adam with learning rate 0.001, global clipping at 5.0, and seed 42. The run allows up to 15 epochs and stops after five epochs without a lower validation loss. The weights from the minimum-validation-loss epoch are restored before evaluating Jackson's recordings.

The 10 ms hop pilot reached a minimum validation loss of 2.1389. A 20 ms hop reached 1.9608 with the original audio boundaries and 1.8782 with low-energy edge trimming. The final configuration was chosen by validation loss. After trimming, the median sequence had 17 frames, and only 3 recordings exceeded the 50-frame limit.

| Metric | Value |
| --- | ---: |
| Test accuracy | 52.80% (264/500) |
| Macro precision | 57.61% |
| Macro recall | 52.80% |
| Macro F1 | 0.5261 |
| Test cross-entropy | 1.2840 |
| Selected epoch | 6 of 11 run |
| Selected validation loss | 1.8782 |
| Selected validation accuracy | 28.80% |
| Trainable parameters | 1,802 |
| CPU training time, including validation | 2.66 s |

The demo predicted 0 for `0_jackson_0.wav`, 5 for `5_jackson_0.wav`, and 7 for `9_jackson_0.wav`. The confusion matrix shows that digit 4 had the highest test recall (47/50), while digit 9 had the lowest (14/50).

## Plots and reports

- `accuracy_graph.png` and `loss_graph.png` show training and validation across epochs. The dashed line marks the selected checkpoint.
- `confusion_matrix.png` shows true digits on rows and predicted digits on columns.
- `hidden_state_heatmap.png` shows every hidden unit across valid frames for the first held-out recording. `hidden_state_evolution.png` traces four fixed units from that recording. The curves show how the same recurrent weights update the representation as speech frames arrive.
- `mfcc_visualization.png` shows raw MFCC values over the corresponding frames. The time axis starts at the first retained frame.
- `gradient_verification.png` and `gradient_check.csv` compare the numerical and analytical gradients.
- `classification_report.csv`, `history.csv`, `example_predictions.csv`, and `summary.json` contain the per-digit results, learning history, example predictions, and run metadata.
- `rnn_weights.npz` is the local checkpoint with the training mean, standard deviation, and maximum frame count used by the WAV demo.

## Run locally

From the repository root in PowerShell with Git and Python 3.11:

```powershell
py -3.11 -m venv Program4/.venv
$python = 'Program4/.venv/Scripts/python.exe'
& $python -m pip install -r Program4/requirements.txt
$env:PYTHONPATH = (Resolve-Path Program4).Path
& $python -m unittest discover -s Program4/tests -v
& $python Program4/gradient_check.py
& $python Program4/prepare_mfcc.py
& $python Program4/program4.py --smoke
& $python Program4/program4.py
& $python Program4/demo.py Program4/data/fsdd/recordings/0_jackson_0.wav
```

Smoke mode uses one epoch and 64 real examples per split. Its artifacts go to `results/smoke/`. The final metrics use the full dataset. The demo accepts one or more WAV paths and prints the predicted digit and its softmax probability.

## Conclusion

The finite-difference check confirmed the manual BPTT implementation on a padded batch. The 1,802-parameter RNN learned digit information from real audio and exceeded the 10% uniform-guess accuracy on the balanced test set. Accuracy on the training speakers remained much higher than on the validation speaker, and the two held-out speakers produced different results. The experiment therefore measures transfer to Jackson's voice under this specific split.

## Viva questions

1. **What is an MFCC?** A coefficient that summarizes the short-time log mel spectrum after a discrete cosine transform.
2. **Why normalize using training frames?** The model must learn its preprocessing statistics without access to held-out voices.
3. **Why use a held-out speaker?** It measures transfer to a voice unseen during training.
4. **What does the hidden state store?** A learned summary of the frames processed so far.
5. **Why is padding masked?** Copying the last state stops padding values from changing the final representation or weight gradients.
6. **What does BPTT do?** It applies the chain rule through the unrolled recurrent steps and sums gradients for the shared weights.
7. **What is the derivative of tanh?** It is $1-\tanh^2(a)$.
8. **Why clip the gradient globally?** A common scale limits the update size while preserving gradient direction.
9. **How is the numerical gradient calculated?** Perturb one parameter in both directions and divide the loss difference by twice the step size.
10. **How do we choose the checkpoint?** Use the minimum validation loss, then report test metrics for that checkpoint.
