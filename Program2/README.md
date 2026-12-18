Program 2: Residual vs Plain CNN, Transfer Learning and Grad-CAM on CIFAR-10
Continuous evaluation lab program.
What this program does
Plain vs Residual CNN: two networks of identical depth, one with skip connections.
BatchNorm and data augmentation: ablation runs (no BN, no augmentation) to show their effect.
Transfer learning: pretrained MobileNetV2 on a CIFAR-10 subset, comparing
frozen feature extraction (only the new classifier is trained)
partial fine-tuning (last 4 blocks + classifier are trained)
Visualisation: feature maps of the residual CNN and Grad-CAM heatmaps for both MobileNetV2 models.
How to run
pip install -r requirements.txt
python program2.py
CIFAR-10 downloads automatically into data/ (ignored by git). Settings such as subset size and epochs are at the top of program2.py.
Outputs (saved in results/)
scratch_curves.png: loss and accuracy of plain vs residual CNNs
feature_maps.png: feature maps from the residual CNN
transfer_curves.png: frozen vs partial fine-tuning
gradcam.png: Grad-CAM explanations
summary.json: final numbers
Results:
Model                                  Test acc  Best    Time(s)                       
Plain + BN + Aug                        0.624   0.624    588.1
Residual + BN + Aug                     0.641   0.641    627.7
Plain, no BN + Aug                      0.118   0.118   1713.0
Residual + BN, no Aug                   0.602   0.617    638.8
MobileNetV2 - Frozen features           0.820   0.820    266.3
MobileNetV2 - Partial fine-tuning       0.844   0.853    269.4
OBSERVATIONS:
*The residual CNN did better than the plain CNN because skip connections help gradients flow.
*Without BatchNorm, the plain network did not train and stayed at about 10% accuracy.
*Partial fine-tuning did better than frozen features, but took longer.
*Grad-CAM shows the fine-tuned model focuses more on the object.