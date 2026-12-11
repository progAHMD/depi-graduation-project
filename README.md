# Automated Visual Quality Inspection System

**DEPI Graduation Project · Data Science and Machine Learning**

An AI-powered manufacturing quality inspection prototype combining **Computer Vision and Generative AI**. A fine-tuned VGG16 classifier screens product images as **Good** or **Defective**, while an optional Gemini visual review generates a structured inspection note to help quality-control staff investigate potential defects and decide what to check next.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-Generative%20AI-4285F4) ![LangChain](https://img.shields.io/badge/LangChain-LLM%20Integration-1C3C3C) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-047954)

**[Live Streamlit demo](https://depi-graduation-project-7.streamlit.app/)** · [Training notebook](notebooks/depi-grad.ipynb) · [Evaluation metrics](results/metrics.json)

## Business problem

Manual visual inspection can be repetitive and inconsistent. Missed defects can lead to rework, scrap or customer returns, while false alarms can reject usable products. Our prototype explores automated image-based screening to support, not replace, human quality-control decisions.

Potential users include quality engineers, production supervisors and manufacturing businesses. Industrial deployment and financial savings have not yet been validated.

## Application demo

### 1. Automated visual inspection

Upload a product image and receive the VGG16 classification decision and raw defect score. In this actual application screenshot, a cable image is flagged for review. The displayed 100.00% is a rounded model score for this image, not overall model accuracy or a guarantee of correctness.

![Streamlit inspection result](assets/inspection_demo.png)

### 2. AI-generated visual review

The optional Gemini integration provides a short structured inspection report: **Possible issue**, **Where to look**, and **Next step**. In this example, Gemini identifies a possible issue with exposed copper strands and recommends manual verification. The text is an advisory observation, not a verified diagnosis or pixel-level localization.

<p align="center"><img src="assets/gemini_review_demo.png" width="745" alt="Gemini visual review showing possible issue, location and recommended manual check"></p>

## How it works

```mermaid
flowchart LR
    A[Product image] --> B[RGB and resize 224 x 224]
    B --> C[VGG16 preprocessing]
    C --> D[Fine-tuned VGG16]
    D --> E{Score at least 0.5?}
    E -->|Yes| F[Defective: flag for review]
    E -->|No| G[Good prediction]
    A --> H[Optional Gemini visual review]
    H --> I[Possible issue, location and next step]
    F --> J[Human quality review]
    I --> J
```

- Image upload through a Streamlit interface.
- Optional Gemini multimodal review through LangChain with structured Pydantic output.
- Download the generated review as JSON for demonstration purposes.
- Gemini reviews the original image independently; it does not change the VGG16 decision.
- The proposed business value is more consistent screening and faster documentation for quality teams; savings and production throughput have not been measured.
- Binary classification with ImageNet-pretrained VGG16.
- Two training stages: frozen backbone, then block 5 fine-tuning.
- Balanced class weights during fine-tuning, with an additional 1.4× multiplier for defective samples; best checkpoint monitored using validation PR-AUC.
- Grad-CAM in the notebook provides a post-training explanation of defect predictions using `block5_conv3`. It is not segmentation or verified defect localization.
- Final model selected using validation average precision; fixed decision threshold of 0.5.

## Dataset

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), accessed through [KaggleHub](https://www.kaggle.com/datasets/ipythonx/mvtec-ad). Seven product categories: bottle, cable, leather, metal nut, screw, wood and transistor.

| Dataset | Images |
|---|---:|
| Total | 2,489 |
| Good | 1,930 |
| Defective | 559 |
| Training | 1,742 |
| Validation | 373 |
| Test | 374 |

The project pools the original training and testing folders, then creates a custom stratified 70/15/15 supervised split by category and label. These results are not directly comparable to the official unsupervised anomaly detection benchmark.

<p align="center"><img src="assets/class_distribution.png" width="420" alt="Class distribution"></p>

<details>
<summary>Explore sample images and defect types</summary>

<img src="assets/sample_images.png" width="480" alt="Normal and defective samples">

<img src="assets/defect_distribution.png" width="650" alt="Defect type counts">

Source: MVTec AD, visualizations from the project's notebook. Dataset imagery is subject to the [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).
</details>

## Methodology

- Seed 42; duplicate image paths removed; stratification by product category and binary label.
- RGB images resized to 224 × 224, batch size 32, VGG16 `preprocess_input` (RGB to BGR and ImageNet channel mean subtraction). The rescaled BGR image below is for visualization only.
- ImageNet VGG16 with `include_top=False`, Flatten (25,088 features), Dropout (0.3), Dense (1, sigmoid), L2 regularization (1e-4). Total parameters: 14,739,777.
- Adam optimizer and binary cross-entropy. EarlyStopping (patience 5, restore best weights) and ModelCheckpoint monitor validation PR-AUC.

| Stage | Trainable parameters | Learning rate | Completed epochs | Validation AP |
|---|---:|---:|---:|---:|
| Frozen feature extraction | 25,089 | 1e-4 | 15 | 78.39% |
| Weighted Block 5 fine-tuning | 7,104,513 | 5e-6 | 7 | 81.11% |

The second stage opens `block5_conv1`, `block5_conv2` and `block5_conv3`. Class weights are approximately 0.6452 (good) and 3.1107 (defective). The fine-tuned checkpoint was selected by scikit-learn validation average precision, which differs from Keras PR-AUC. Best monitored fine-tuning epoch: 2 (validation PR-AUC 0.7890). Later epochs show overfitting; the selected checkpoint is not the final epoch.

![Category distribution](assets/category_distribution.png)

![Preprocessing](assets/preprocessing_steps.png)

<details><summary>Training curves</summary>

![Accuracy](assets/learning_curve_accuracy.png)

![Loss](assets/learning_curve_loss.png)

![PR-AUC](assets/learning_curve_pr_auc.png)

</details>

## Results

Saved notebook outputs on 374 held-out images at threshold 0.5 (defective = positive class).

| Metric | Score |
|---|---:|
| Test accuracy | **90.9%** |
| Defect precision | 82.4% |
| Defect recall | 74.4% |
| Defect F1-score | 78.2% |
| Selected model validation AP | 81.11% |

| Actual / Predicted | Good | Defective |
|---|---:|---:|
| Good | 279 | 13 |
| Defective | 21 | 61 |

340 of 374 images were correctly classified; 61 of 82 defective images were detected. 21 defects were missed and 13 good images were flagged incorrectly.

### Per-category evaluation

| Category | Test images | Defective images | Accuracy | Defect recall |
|---|---:|---:|---:|---:|
| bottle | 44 | 9 | 93.2% | 100.0% |
| cable | 56 | 13 | 89.3% | 53.8% |
| leather | 55 | 13 | 96.4% | 84.6% |
| metal_nut | 51 | 14 | 84.3% | 50.0% |
| screw | 72 | 18 | 87.5% | 77.8% |
| transistor | 47 | 6 | 87.2% | 66.7% |
| wood | 49 | 9 | 100.0% | 100.0% |

![Per-category evaluation](assets/category_performance.png)

Cable and metal nut account for 13 of 21 missed defects. Perfect recall on bottle and wood is based on nine defective test images each, not a guarantee of industrial performance.

### Explainability: Grad-CAM

![Grad-CAM example](assets/gradcam_example.png)

Grad-CAM highlights regions contributing positively to the defect score, using the last convolutional layer. The example is a correctly classified defective image; the heatmap does not verify the true defect boundary.

See [metrics.json](results/metrics.json) and the [notebook](notebooks/depi-grad.ipynb). These are saved experimental results, not independently reproduced or production-line validated.

## Run the application locally

```bash
git lfs install
git clone https://github.com/progAHMD/depi-graduation-project.git
cd depi-graduation-project
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. Use a Python/TensorFlow combination compatible with the installed TensorFlow release; matching the notebook's TensorFlow version is recommended.

Install Git LFS before cloning if it is not already installed. Confirm that `inspection_model.keras` is a real model file next to `app.py`, not a Git LFS pointer or an extracted directory. If the trained model is not available from the repository, export it from the final notebook and copy it into the project root.

### Configure Gemini (optional)

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey). Create `.streamlit/secrets.toml` locally:

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
```

Alternatively, set the `GEMINI_API_KEY` environment variable. The updated review module also supports a local `.env` file via `python-dotenv`. Never commit credentials; keep `.env` and `.streamlit/secrets.toml` in `.gitignore`.

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a PNG or JPEG from a supported product category to run classification. Click **Analyze image with Gemini** to request the optional review. Classification runs locally without a GPU or dataset; Gemini requires internet access and a valid API key. Requesting a review sends the uploaded image to Google's API, so do not submit confidential production images without authorization.

## Technology stack

| Component | Technology |
|---|---|
| Classification | TensorFlow / Keras, VGG16 |
| Data preparation | Python, pandas, NumPy, scikit-learn |
| Visual review | Google Gemini, LangChain, Pydantic |
| Interface | Streamlit |
| Training | Kaggle, KaggleHub |
| Model storage | Git LFS |

## Repository structure

```text
app.py                     # Streamlit application
gemini_visual_review.py    # Optional AI inspection review
inspection_model.keras     # Trained model (Git LFS, when available)
requirements.txt          # Application dependencies
requirements-notebook.txt # Training dependencies
notebooks/depi-grad.ipynb  # Training and evaluation
assets/                   # Visualizations and application screenshots
results/                  # Saved classification metrics
```

## Train the model

Open `notebooks/depi-grad.ipynb` in Kaggle. Attach/access `ipythonx/mvtec-ad`, enable GPU acceleration, and run the cells in order. Initial download of ImageNet weights may require internet access. The model selection cell assigns the selected checkpoint to `model`. Export it with `model.save("/kaggle/working/inspection_model.keras")` after running that cell, or copy the selected checkpoint to that filename. For a local notebook environment, additional libraries are listed in `requirements-notebook.txt`; Kaggle-specific paths would need adjusting.

## Roadmap

- Improve defect recall and evaluate on independent production-line images.
- Extend the existing per-category error analysis and compare model architectures.
- Investigate pixel-level defect localization and real-time camera integration.
- Validate an industrial pilot with appropriately licensed data.

## Team

- Ahmed Abdelbaset Abdallah
- Yousef Mohamed Elsayed
- Ahemd Kamel Mahdi
- Ahmed Hossam Fadel
- Saeed Mohamed Saeed

**Mentor:** Mahmoud Talaat  
**Program:** Digital Egypt Pioneers Initiative (DEPI)  
**Track:** Data Science and Machine Learning

## Dataset attribution and usage

Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html).

MVTec AD is distributed under CC BY-NC-SA 4.0. This is an educational, non-commercial prototype; commercial deployment requires appropriate rights and further validation. The dataset archive is not bundled. Any distribution of trained model weights must comply with applicable dataset and model licensing terms. No source-code license is assumed; the team should choose one before granting reuse rights.
