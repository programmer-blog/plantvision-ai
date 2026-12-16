# PlantVision AI — Thesis Artifact Audit

Status: recovery complete; dataset provenance and model validation remain open.

## Recovered evidence
- Final-Thesis-Report.pdf — historical research documentation; reported potato CNN test accuracy 92.83%, tuned ResNet-50 99.37%. These are not new project benchmarks.
- potato.zip — 2,152 images: Early Blight 1,000; Late Blight 1,000; Healthy 152. SHA-256: `aec5a45382e998c5e81eb63c88e6f868b6af0711627b88385dedbc7e412be521`.
- CNN_for_potatoes_Analtices_confusion_matrics.ipynb — 128x128 RGB input, three convolution/pooling blocks (32/64/128 filters), flatten, dense 128, three-class softmax; Adam, sparse categorical cross-entropy, batch 16, 20 epochs. Generator rescaling 1/255.
- 1. Potato cnn results.txt — 2,248 training and 562 validation samples; reported best validation accuracy 99.4662%. No separate test set in recovered CNN notebook.
- resnet_potato_final.ipynb — ImageNet-pretrained ResNet-50, 224x224 RGB, global average pooling, dropout, dense 256, three-class softmax. Adam and SGD variants. Uses 1/255 rescaling and directory splits; does not explicitly freeze earlier layers before marking final layers trainable.
- Additional potato notebooks, pepper and tomato research files — archival references, outside first-release scope.
- 1.keras — legacy CNN candidate with unverified crop identity; no verified trained potato checkpoint. 1.h5 was previously assessed as incomplete. Tomato model is outside scope.

## Reconciliation and limitations
The thesis, recovered logs and notebooks contain differing dataset counts, image dimensions, split ratios and metrics. The historical 2,810-image dataset is not the uploaded 2,152-image archive. The CNN shares a random-augmentation generator between training and validation. Earlier residual-network notebooks use shuffle/take/skip splitting; the final ResNet notebook uses unseeded random directory splitting. Related augmented images may cross splits; actual historical leakage is unverified. Historical scores are not comparable to new independent test metrics. No training or inference was performed for this document.

## Outstanding gates
- Verify upstream dataset source and redistribution/training terms; do not publish archive until cleared.
- Audit near-duplicate/related leaves and label quality; record group assignments and immutable splits.
- Keep independent test images separate from model selection; verify external field data provenance.
- Document legacy model limitations; no need to repair legacy model for initial release.

## Class mapping (explicit contract)
0: Potato___Early_blight -> early_blight
1: Potato___Late_blight -> late_blight
2: Potato___healthy -> healthy
