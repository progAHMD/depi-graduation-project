# Automated Visual Quality Inspection System

**DEPI Graduation Project · Data Science and Machine Learning**

An AI-powered manufacturing quality inspection prototype combining **Computer Vision and Generative AI**. A fine-tuned VGG16 classifier screens product images as **Good** or **Defective**, while an optional Gemini visual review generates a structured inspection note to help quality-control staff investigate potential defects and decide what to check next.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-Generative%20AI-4285F4) ![LangChain](https://img.shields.io/badge/LangChain-LLM%20Integration-1C3C3C) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-047954)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://depi-graduation-project-7.streamlit.app/)

## Live Application

Try our AI-powered visual quality inspection system.
Upload a product image, receive an automated inspection
result, and generate a detailed visual review using Gemini AI.

[Launch the Application](https://depi-graduation-project-7.streamlit.app/)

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
- Balanced class weights during fine-tuning; best checkpoint monitored using validation PR-AUC.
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

## Results

Saved outputs from the final classification notebook, evaluated on 374 held-out images at threshold 0.5:

| Metric | Score |
|---|---:|
| Test accuracy | **89.3%** |
| Defect precision | 81.8% |
| Defect recall | 65.9% |
| Defect F1-score | 73.0% |
| Fine-tuned validation average precision | 78.75% |

The classification report implies 54 detected defects, 28 missed defects, 280 correctly accepted good images and 12 false alarms. The prototype is not production-ready; defect recall requires further improvement. See [saved metrics](results/metrics.json) and the [training notebook](notebooks/depi-grad.ipynb) for the original outputs. Results have not been independently reproduced.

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

Open `notebooks/depi-grad.ipynb` in Kaggle. Attach/access `ipythonx/mvtec-ad`, enable GPU acceleration, and run the cells in order. Initial download of ImageNet weights may require internet access. The final cell exports the selected model. For a local notebook environment, additional libraries are listed in `requirements-notebook.txt`; Kaggle-specific paths would need adjusting.

## Team

- Ahmed Abdelbaset Abdallah
- Youssef Moahmed ElSayed
- Ahemd Kamel Mahdi
- Ahmed Hossam Fadel
- Saeed Mohamed Saeed

**Mentor:** Mahmoud Talaat  
**Program:** Digital Egypt Pioneers Initiative (DEPI)  
**Track:** Data Science and Machine Learning

## Dataset attribution and usage

Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html).

MVTec AD is distributed under CC BY-NC-SA 4.0. This is an educational, non-commercial prototype; commercial deployment requires appropriate rights and further validation. The dataset archive is not bundled. Any distribution of trained model weights must comply with applicable dataset and model licensing terms. No source-code license is assumed; the team should choose one before granting reuse rights.
