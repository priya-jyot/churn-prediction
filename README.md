# Customer Churn Prediction App

## Overview
This is a Streamlit-based web application designed to analyze customer data and predict churn. It provides exploratory data analysis (EDA) tools and machine learning models to identify customers who are likely to stop using the service.

## Features
- **Data Upload**: Upload your customer data in CSV format.
- **Exploratory Data Analysis (EDA)**:
    - Visualize churn distribution.
    - View correlation heatmaps.
    - Analyze missing values.
- **Model Training**: Train machine learning models directly within the app:
    - Logistic Regression
    - Random Forest
    - XGBoost (if available)
- **Churn Prediction**: Input parameters for a new customer to predict whether they are likely to churn.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd churn_prediction
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    # On Windows
    venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

2.  **Interact with the App:**
    - Upload your dataset (CSV).
    - Select the target column (if not automatically detected as 'churn').
    - Explore the visualizations.
    - Choose a model to train and view its accuracy.
    - Use the prediction form to test with new data.

## Project Structure
- `app.py`: The main Streamlit application script.
- `requirements.txt`: List of Python dependencies.
- `Customer_Churn_Prediction.ipynb`: Jupyter notebook for initial analysis and model experimentation.
