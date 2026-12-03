# Model card

**Intended use:** research and education on explainable, calibrated chest X-ray triage. Not for diagnosis or clinical decisions.
**Inputs:** frontal chest X-ray (PNG/JPG/DICOM), resized to 224x224. **Outputs:** calibrated probability, status (positive / negative / uncertain) and Grad-CAM heatmap for pneumonia, tuberculosis, pleural effusion, cardiomegaly.
**Training data:** NIH ChestX-ray14, CheXpert, Shenzhen, Montgomery, TBX11K. **External test:** VinDr-CXR.
**Splits:** patient-level train/val/calib/test with perceptual-hash duplicate merging; calibration is fit on the held-out calib split. **Calibration:** per-class temperature scaling (optional intercept), operating point by Youden J, "uncertain" band of +/-0.10 around each threshold.
**Known risks:** label noise, dataset shortcuts, demographic and scanner shift, no out-of-distribution detector for non-chest or lateral images. Report real metrics from `reports/` here after training, including per-source and per-class results.
