# Post-Surgical Complication Predictor Using a Swarm-Based Multi-Agent System

<p align="center">

**An Intelligent Multi-Agent Framework for Integrated Patient Risk Estimation**

</p>

---

## 1. Project Overview

The **Post-Surgical Complication Predictor Using a Swarm-Based Multi-Agent System** is a research-oriented project designed to estimate patient complication risk by integrating physiological measurements, laboratory parameters, and wound image analysis.

The proposed framework consists of multiple specialized prediction agents that independently analyze different aspects of patient data. Their outputs are combined through an Adaptive Risk Fusion mechanism and a Meta-Agent to generate an overall risk score.

The wound analysis component integrates two deep learning architectures:

- **U-Net:** Performs wound image segmentation to identify wound regions.
- **ResNet18:** Performs wound severity classification across 10 classes.

The system combines machine learning, deep learning, and multi-agent coordination within a unified inference pipeline supported by a Streamlit interface.

> **Disclaimer:** This project is an academic research prototype. It is not clinically validated and must not be used as a substitute for professional medical diagnosis or treatment decisions.

---

## 2. Objectives

- Develop specialized agents for physiological and laboratory risk estimation.
- Perform wound image segmentation using U-Net.
- Classify wound severity using ResNet18.
- Integrate multiple agent predictions using Adaptive Risk Fusion.
- Develop a Meta-Agent for additional risk estimation.
- Generate a unified risk score using weighted fusion.
- Provide an integrated inference interface for risk prediction.

---

## 3. System Architecture

The proposed system consists of five major components.

### 3.1 Vitals Agent

The Vitals Agent analyzes physiological measurements to estimate patient risk.

| Parameter | Description |
|---|---|
| Algorithm | Logistic Regression |
| Number of Features | 7 |
| Input | Physiological measurements |
| Output | Vitals Risk Score |

### 3.2 Laboratory Agent

The Laboratory Agent analyzes laboratory measurements to generate a laboratory-based risk score.

| Parameter | Description |
|---|---|
| Algorithm | Logistic Regression |
| Number of Features | 14 |
| Input | Laboratory measurements |
| Output | Laboratory Risk Score |

### 3.3 Wound Analysis Agent

The Wound Analysis Agent combines two deep learning models for wound image analysis.

**A. U-Net – Wound Segmentation**

U-Net identifies wound regions from input images and generates segmentation masks.

**B. ResNet18 – Wound Severity Classification**

ResNet18 classifies wound images into 10 severity classes using transfer learning with ImageNet-pretrained weights.

**Combined Wound Risk Calculation**

The wound risk score combines the segmentation-based and severity-based risk scores:

$$
R_w = 0.5 \times R_{seg} + 0.5 \times R_{sev}
$$

Where:

- $R_w$ = Combined wound risk score
- $R_{seg}$ = Segmentation-based risk score
- $R_{sev}$ = Severity-based risk score

### 3.4 Adaptive Risk Fusion

The Adaptive Risk Fusion mechanism combines the outputs of the Vitals, Laboratory, and Wound Agents.

The normalized weight assigned to each agent is proportional to its individual risk score.

**Weight Calculation**

$$
w_i = \frac{R_i}{R_v + R_l + R_w}
$$

**Adaptive Risk Calculation**

$$
R_{adaptive} = w_v R_v + w_l R_l + w_w R_w
$$

Where:

| Symbol | Description |
|---|---|
| $R_v$ | Vitals Risk |
| $R_l$ | Laboratory Risk |
| $R_w$ | Wound Risk |
| $w_v$ | Vitals Agent Weight |
| $w_l$ | Laboratory Agent Weight |
| $w_w$ | Wound Agent Weight |
| $R_{adaptive}$ | Adaptive Risk Score |

If all three agent risk scores are zero, equal weights are assigned.

### 3.5 Meta-Agent

The Meta-Agent uses Logistic Regression to generate an additional risk estimate using 13 engineered features.

| No. | Feature |
|---:|---|
| 1 | Vitals_Risk |
| 2 | Labs_Risk |
| 3 | Agent_Average |
| 4 | Agent_Max |
| 5 | Agent_Min |
| 6 | Agent_Difference |
| 7 | Risk_Hour_Interaction |
| 8 | Risk_ICULOS_Interaction |
| 9 | Age |
| 10 | Gender |
| 11 | HospAdmTime |
| 12 | ICULOS |
| 13 | Hour |

**Important:** The Meta-Agent uses Vitals and Laboratory risk information along with patient information and engineered interaction features. Wound Risk is not directly included in these 13 Meta-Agent features.

### 3.6 Final Risk Prediction

The final risk score combines the Adaptive Risk Fusion output and the Meta-Agent prediction.

$$
R_{final} = 0.60 \times R_{adaptive} + 0.40 \times R_{meta}
$$

Where:

- $R_{adaptive}$ = Adaptive Risk Fusion score
- $R_{meta}$ = Meta-Agent risk score
- $R_{final}$ = Final overall risk score

**Risk Classification**

| Risk Score | Risk Category |
|---|---|
| $R_{final} < 0.40$ | Low |
| $0.40 \leq R_{final} < 0.65$ | Medium |
| $R_{final} \geq 0.65$ | High |

*The risk thresholds are implementation-defined and have not been clinically validated.*

---

## 4. System Workflow

The complete prediction workflow consists of the following stages:

1. **Patient Data Input:** Physiological measurements, laboratory values, patient information, and wound images are provided.
2. **Vitals Analysis:** The Vitals Agent processes seven physiological features.
3. **Laboratory Analysis:** The Laboratory Agent processes fourteen laboratory features.
4. **Wound Segmentation:** U-Net identifies wound regions in the input images.
5. **Wound Severity Classification:** ResNet18 classifies wound severity into ten classes.
6. **Wound Risk Calculation:** Segmentation and severity risk scores are combined.
7. **Adaptive Risk Fusion:** The three specialized agent outputs are combined using normalized adaptive weights.
8. **Meta-Agent Prediction:** The Meta-Agent generates an additional risk estimate using thirteen engineered features.
9. **Final Risk Estimation:** Adaptive and Meta-Agent predictions are combined using weighted fusion.
10. **Risk Categorization:** The final score is classified into Low, Medium, or High risk.

---

## 5. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Machine Learning Algorithm | Logistic Regression |
| Deep Learning Framework | PyTorch |
| Segmentation Architecture | U-Net |
| Classification Architecture | ResNet18 |
| Transfer Learning | ImageNet Pretrained Weights |
| Data Processing | NumPy, Pandas |
| Image Processing | OpenCV |
| Development Environment | Google Colab, Jupyter Notebook |
| Code Editor | Visual Studio Code |
| User Interface | Streamlit |

---

## 6. Model Training and Evaluation

### 6.1 U-Net Wound Segmentation

The U-Net model was evaluated on the first 100 images from the validation dataset containing 4,700 images.

**Evaluation Results**

| Metric | Result |
|---|---:|
| Mean Dice Coefficient | 0.6952 |
| Median Dice Coefficient | 0.8327 |
| Mean Intersection over Union (IoU) | 0.6086 |
| Median IoU | 0.7133 |
| Mean Ground Truth Wound Area | 3.0027% |
| Mean Predicted Wound Area | 3.3130% |

*Note: These metrics represent a preliminary evaluation using 100 validation images, not the entire validation dataset.*

### 6.2 ResNet18 Wound Severity Classification

The ResNet18 model was developed for 10-class wound severity classification using transfer learning.

**Training Configuration**

| Parameter | Configuration |
|---|---|
| Model Architecture | ResNet18 |
| Pretrained Weights | ImageNet |
| Number of Classes | 10 |
| Training Images | 18,801 |
| Validation Images | 4,701 |
| Input Image Size | 128 × 128 |
| Image Channels | RGB (3) |
| Number of Epochs | 5 |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Batch Size | 64 |

**Classification Performance**

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | 64.60% |
| Macro F1-Score | 57.05% |

### 6.3 Integrated System Testing

An end-to-end integration test was performed to verify the interaction between the specialized agents, Adaptive Risk Fusion, and the Meta-Agent.

**Agent Risk Scores**

| Component | Risk Score |
|---|---:|
| Vitals Agent | 0.4698 |
| Laboratory Agent | 0.4916 |
| Wound Agent | 0.4386 |

**Adaptive Agent Weights**

| Agent | Normalized Weight |
|---|---:|
| Vitals Agent | 0.335571 |
| Laboratory Agent | 0.351143 |
| Wound Agent | 0.313286 |

**Final Prediction Results**

| Component | Result |
|---|---:|
| Adaptive Risk Score | 0.4677 |
| Meta-Agent Risk Score | 0.3823 |
| Final Risk Score | 0.4335 |
| Final Risk Percentage | 43.35% |
| Risk Category | Medium |

*Note: These values represent one technical integration test. They do not represent overall prediction accuracy, clinical effectiveness, or validation across a patient population.*

---

## 7. Repository Structure

The project repository is organized into the following notebooks and documentation files.

```text
Post_Surgical_Complication_Predictor/
│
├── 01_Agent_Training.ipynb
│
├── 02_Wound_Segmentation_UNet.ipynb
│
├── 03_Wound_Severity_ResNet18.ipynb
│
├── 04_Inference_Testing.ipynb
│
├── 05_Integrated_System.ipynb
│
├── README.md
│
└── .gitignore
```

| File | Description |
|---|---|
| `01_Agent_Training.ipynb` | Training of the specialized prediction agents |
| `02_Wound_Segmentation_UNet.ipynb` | U-Net wound segmentation implementation |
| `03_Wound_Severity_ResNet18.ipynb` | ResNet18 wound severity classification |
| `04_Inference_Testing.ipynb` | Model inference and testing |
| `05_Integrated_System.ipynb` | Integration of the agents and final risk prediction |
| `README.md` | Project documentation |
| `.gitignore` | Excludes unnecessary files, datasets, model checkpoints, and secrets |

---

## 8. Dataset and Research Considerations

The project uses physiological, laboratory, and wound image data for developing and evaluating its individual components.

The clinical dataset used for the physiological and laboratory prediction components is sepsis-related and is not specifically a dedicated post-surgical complication dataset.

The wound analysis component uses image data for segmentation and severity classification.

Due to the difference between the available clinical dataset and the intended post-surgical application, the proposed system should be considered a research prototype demonstrating multi-agent risk estimation.

**Dataset files and trained model checkpoints are not included in this repository.**

---

## 9. Limitations

- The proposed framework has not undergone clinical validation.
- The physiological and laboratory prediction components use a sepsis-related dataset rather than a dedicated post-surgical complication dataset.
- U-Net segmentation metrics are based on a preliminary evaluation of 100 validation images.
- ResNet18 classification performance requires further improvement and evaluation.
- The final risk thresholds are implementation-defined.
- The integrated system results represent a technical test rather than population-level model performance.
- The system requires evaluation using representative post-surgical clinical datasets before any real-world application.

---

## 10. Future Enhancements

- Evaluate the framework using dedicated post-surgical complication datasets.
- Improve wound segmentation and severity classification performance.
- Explore advanced adaptive agent coordination strategies.
- Perform extensive validation across diverse patient populations.
- Improve the interpretability and explainability of individual agent predictions.
- Evaluate the robustness of the integrated prediction pipeline.
- Conduct appropriate clinical validation and safety assessments before considering real-world deployment.

---

## 11. Conclusion

This project demonstrates a swarm-based multi-agent approach for integrating physiological measurements, laboratory parameters, and wound image analysis into a unified risk estimation framework.

By combining Logistic Regression, U-Net, ResNet18, Adaptive Risk Fusion, and a Meta-Agent, the proposed system illustrates how multiple specialized prediction models can collaborate to generate an overall risk estimate.

The implementation provides a foundation for further research into intelligent, multimodal, and collaborative healthcare prediction systems.

---

## 12. Acknowledgment

This project was developed as an academic research initiative exploring the integration of machine learning, deep learning, and multi-agent systems for healthcare-related risk estimation.