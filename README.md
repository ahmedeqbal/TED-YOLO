# TED-YOLO: Transmission-Emission Decomposition for Fire and Smoke Detection

Reference implementation of the paper *TED-YOLO: Weakly Supervised Transmission-Emission
Decomposition for Fire and Smoke Detection*.

TED-YOLO treats fire and smoke not as opaque objects but as two opposite perturbations of scene
radiance. Smoke attenuates the background in a multiplicative way, while fire adds radiance. A compact
network learns to invert this image formation model and recover a smoke transmission field and a fire
emission field, using only the bounding box annotations that fire datasets already provide. The two
physical maps are then supplied to a YOLO26 detector through a minimal input stem, leaving the rest of
the detector unchanged.

## Method overview

The framework has two phases.

Phase 1 trains a compact U-Net to predict a background layer, a smoke transmission map, and a fire
emission map. Supervision comes from the detection boxes alone, combined with a saturation cue and a
set of disentanglement constraints that keep the two maps class specific. A quantitative gate verifies
the selectivity of the learned maps before they are used.

Phase 2 freezes the decomposition and injects the transmission and emission maps into a YOLO26
detector through a widened first convolution. The widened kernel is warm started from the pretrained
three channel kernel, so the model begins identical to the baseline and learns how much to rely on the
physical maps. Every other component of the detector is unchanged, so any difference against the
baseline is attributable to the decomposition.

## Repository contents

```
TED_YOLO_reference_implementation.ipynb   complete, runnable implementation
requirements.txt                          dependencies
README.md                                 this file
```

## Requirements

```
pip install -r requirements.txt
```

`requirements.txt`:

```
ultralytics>=8.3.0
torch
opencv-python
pyyaml
matplotlib
```

A CUDA GPU is recommended. The decomposition trains at 256 resolution and the detector at 768.

## Dataset

The code expects a fire and smoke dataset in YOLO format:

```
data_root/
  train/images/   train/labels/
  valid/images/   valid/labels/
  test/images/    test/labels/
```

Each label file holds one line per object, `class_id cx cy w h`, with class 0 for fire and class 1 for
smoke. Set `CONFIG["data_root"]` in the notebook to your dataset path.

## How to run

Open the notebook and run top to bottom.

1. Sections 1 to 6 train the decomposition network and save `decomp_best.pt`.
2. Section 7 prints the decomposition quality gate.
3. Sections 8 to 10 inject the frozen decomposition into YOLO26, train the baseline and TED-YOLO under
   identical settings, and evaluate both on the held out test split.

## Reproducing results

The trained weights, the frozen decomposition checkpoint, and the generated `data.yaml` are written
under the output directory. To reproduce a test score, run the setup, model, loss, and stem cells to
define the classes, then load `ted/weights/best.pt` and call the evaluation function. The detector
weights contain the custom stem, so the class definitions in the notebook must be in scope before
loading.

The ablations in the paper follow the same pipeline. Feed only the transmission or only the emission
channel to study each map, replace the widened convolution with a pointwise squeeze for the fusion
study, and retrain the decomposition without the disjointness and suppression terms for the objective
study.

## Citation

If you use this code, please cite the paper:

```
@article{tedyolo,
  title   = {TED-YOLO: Weakly Supervised Transmission-Emission Decomposition for Fire and Smoke Detection},
  author  = {Iqbal, Ahmed and Ahmad, Naveed},
  journal = {},
  year    = {}
}
```

## License

Released under the MIT License. The Ultralytics YOLO dependency is distributed under AGPL-3.0; review
its terms before any commercial use.
