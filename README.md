# Automated Visual Quality Inspection System

**DEPI Graduation Project · Data Science and Machine Learning**

A computer vision prototype for manufacturing quality inspection. The system analyzes product images and predicts whether an item is **Good** or **Defective**, helping quality-control staff flag potentially faulty products for review.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-047954)

## Business problem

Manual visual inspection can be repetitive and inconsistent. Missed defects can lead to rework, scrap or customer returns, while false alarms can reject usable products. Our prototype explores automated image-based screening to support, not replace, human quality-control decisions.

Potential users include quality engineers, production supervisors and manufacturing businesses. Industrial deployment and financial savings have not yet been validated.

## How it works

```mermaid
flowchart LR
    A[Product image] --> B[RGB and resize 224 x 224]
    B --> C[VGG16 preprocessing]
    C --> D[Fine-tuned VGG16]
    D --> E{Score at least 0.5?}
    E -->|Yes| F[Defective: flag for review]
    E -->|No| G[Good prediction]
```

- Image upload through a Streamlit interface.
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
git clone https://github.com/progAHMD/depi-graduation-project.git
cd depi-graduation-project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. Use a Python/TensorFlow combination compatible with the installed TensorFlow release; matching the notebook's TensorFlow version is recommended.

1. Run the notebook on Kaggle with a GPU, or use your already-trained selected checkpoint.
2. Run the final export cell to create `inspection_model.keras` and download that file from Kaggle Output.
3. Place the **file** (not an extracted folder) next to `app.py`. Model weights are not included in this repository package.
4. Start Streamlit:

```bash
streamlit run app.py
```

Open http://localhost:8501 and upload a PNG or JPEG of one of the supported product categories. The model runs locally; no dataset or GPU is needed for inference. The displayed score is not a calibrated probability or defect area estimate.

## Train the model

Open `notebooks/depi-grad.ipynb` in Kaggle. Attach/access `ipythonx/mvtec-ad`, enable GPU acceleration, and run the cells in order. Initial download of ImageNet weights may require internet access. The final cell exports the selected model. For a local notebook environment, additional libraries are listed in `requirements-notebook.txt`; Kaggle-specific paths would need adjusting.

## Roadmap

- Improve defect recall and evaluate on independent production-line images.
- Add error analysis and compare model architectures.
- Investigate pixel-level defect localization and real-time camera integration.
- Validate an industrial pilot with appropriately licensed data.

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

MVTec AD is distributed under CC BY-NC-SA 4.0. This is an educational, non-commercial prototype; commercial deployment requires appropriate rights and further validation. The dataset archive and trained model weights are not bundled. No source-code license is assumed; the team should choose one before granting reuse rights.
