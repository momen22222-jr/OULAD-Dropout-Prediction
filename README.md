# OULAD Student Dropout Prediction

A Big Data Analytics project that uses the Open University Learning Analytics Dataset (OULAD) to analyze student engagement and support the prediction of student dropout.

## 1. Project Overview

The project aims to analyze student academic records and online learning activities to identify patterns associated with student dropout.

The project uses PySpark for large-scale data processing, Python for data analysis, and machine learning techniques for dropout prediction.

The project is divided into four main stages:

1. Dataset collection and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Machine Learning and dropout prediction.
4. Interactive dashboard and results presentation.

## 2. Dataset

**Dataset:** Open University Learning Analytics Dataset (OULAD).

The dataset contains seven CSV files:

| File | Description |
|---|---|
| assessments.csv | Assessment information |
| courses.csv | Course and presentation information |
| studentAssessment.csv | Student assessment results |
| studentInfo.csv | Student demographic and academic information |
| studentRegistration.csv | Student registration information |
| studentVle.csv | Student interactions with virtual learning materials |
| vle.csv | Virtual Learning Environment activity information |

### Dataset Installation

The original dataset is not included in this GitHub repository because of GitHub's file size limitations.

Each team member must obtain the OULAD dataset and place the seven CSV files inside:

`data/original/`

## 3. Project Structure

```text
OULAD-Dropout-Prediction/
│
├── data/
│   ├── original/          # Original OULAD CSV files (not uploaded)
│   └── processed/         # Cleaned and processed datasets
│
├── documentation/
│   ├── data_dictionary.md
│   ├── dataset_description.md
│   ├── handoff_to_modeling_team.md
│   └── preprocessing_report.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_quality_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   └── 04_student_vle_processing.ipynb
│
├── outputs/
│   └── reports/
│
├── src/
│   ├── data_cleaning.py
│   ├── data_loader.py
│   └── vle_processing.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Technologies Used

- Python
- Apache Spark (PySpark)
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook / Google Colab
- Git and GitHub

## 5. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/momen22222-jr/OULAD-Dropout-Prediction.git
cd OULAD-Dropout-Prediction
```

### Step 2: Create a virtual environment

```bash
python3 -m venv venv
```

Activate it on macOS:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add the dataset

Place all seven original CSV files inside:

```text
data/original/
```

### Step 5: Run the notebooks

Execute the notebooks in the following order:

1. `01_dataset_exploration.ipynb`
2. `02_data_quality_analysis.ipynb`
3. `03_data_preprocessing.ipynb`
4. `04_student_vle_processing.ipynb`

## 6. Team Responsibilities

| Team Member | Responsibilities |
|---|---|
| Momen Abdullah | Dataset collection, exploration, cleaning, preprocessing, and PySpark VLE processing |
| Moaz Abdelkader | Dropout target engineering, feature engineering, EDA, and statistical analysis |
| Ahmed | Machine learning models, evaluation, SHAP explanations, and fairness analysis |
| Aya | Streamlit dashboard, technical report, presentation, and system integration |

## 7. Current Project Progress

### Completed: Data Preparation

- Dataset downloaded and organized.
- Seven CSV files identified and loaded.
- Dataset structure and relationships explored.
- Data quality analysis performed.
- Categorical features inspected.
- Data preprocessing implemented.
- PySpark student VLE processing developed.
- Documentation prepared for the modeling team.

### Remaining Project Stages

- Dropout target engineering.
- Feature engineering and EDA.
- Machine learning implementation and evaluation.
- Explainability and fairness analysis.
- Interactive dashboard development.
- Final report and presentation.

## 8. Documentation

Additional project documentation is available in the `documentation/` directory:

- `dataset_description.md`: Dataset overview and information.
- `data_dictionary.md`: Dataset columns and their meanings.
- `preprocessing_report.md`: Data preparation and cleaning procedures.
- `handoff_to_modeling_team.md`: Instructions and information for the modeling team.

## 9. Reproducibility

To reproduce the preprocessing workflow:

1. Clone the repository.
2. Download the original OULAD dataset.
3. Place the CSV files inside `data/original/`.
4. Install the required Python dependencies.
5. Execute the notebooks in their specified order.

**Note:** Processed datasets and original CSV files are excluded from GitHub. They must be generated locally by executing the preprocessing workflow.

---

**Project:** OULAD Student Dropout Prediction  
**Course:** Big Data Analytics  
**Repository:** https://github.com/momen22222-jr/OULAD-Dropout-Prediction