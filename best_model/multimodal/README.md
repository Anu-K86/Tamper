## Multimodal Medical Image Forensics (CT/MRI/X-ray)

This folder adds a **cross‑modality tamper forensics pipeline** on top of the existing CT-only model.

### What you get

- **Multimodal dataset support**: CT, MRI, X‑ray (and more) via a single CSV manifest.
- **Cross‑modality fusion**: Transformer attention over per‑modality embeddings (handles missing modalities).
- **GAN-style tamper augmentation**: synthetic tamper generation + optional PatchGAN refinement hooks.
- **Metadata verification**: DICOM tag extraction + simple inconsistency checks.
- **Report generation**: JSON report combining model confidence + metadata checks.

### Dataset format (manifest)

Create `datasets/multimodal_manifest.csv` with columns:

- `case_id`: same ID for all modalities belonging to the same patient/case
- `label`: `0` authentic, `1` tampered (case-level label)
- `ct_path`, `mri_path`, `xray_path`: paths to images (any can be empty)
- `dicom_path` (optional): path to a `.dcm` for metadata checks

Example row:

```text
case_id,label,ct_path,mri_path,xray_path,dicom_path
case_001,1,datasets/ct/001.png,datasets/mri/001.png,,datasets/dicom/001.dcm
```

### Train (fusion classifier)

From `best_model/`:

```bash
python -m multimodal.train_fusion --manifest datasets/multimodal_manifest.csv --epochs 10
```

### Run a single-case forensic report

```bash
python -m multimodal.report_case --manifest datasets/multimodal_manifest.csv --case-id case_001
```

