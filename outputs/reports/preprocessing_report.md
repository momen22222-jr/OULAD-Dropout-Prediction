
# OULAD Data Preprocessing Report

## 1. Project Overview

This report documents the data cleaning and preprocessing
of the Open University Learning Analytics Dataset (OULAD).

## 2. Dataset Preparation

Seven original CSV datasets were loaded using PySpark.

## 3. Data Cleaning

The following operations were performed:

- Standardized string values.
- Converted empty strings and '?' placeholders to NULL.
- Converted numerical columns to appropriate data types.
- Removed exact duplicate records.
- Preserved meaningful missing values.

## 4. Student VLE Processing

The studentVle dataset was processed using PySpark.

Two additional datasets were generated:

- student_vle_daily
- student_engagement

## 5. Engagement Features

The student engagement dataset includes:

- Total clicks.
- Active days.
- Average daily clicks.
- Maximum daily clicks.
- Resource-day interactions.

## 6. Storage

Processed datasets were saved in Parquet format.

## 7. Important Modeling Note

Full-course engagement statistics should not be used directly
for early dropout prediction.

The daily VLE data is retained so that the modeling team can
calculate features using only the agreed early prediction period.

## 8. Limitations

Missing demographic and assessment information has been
preserved where its absence has a meaningful interpretation.

Further feature engineering and target-variable creation
are assigned to the modeling team.
