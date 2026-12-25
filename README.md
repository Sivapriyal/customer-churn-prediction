# Customer Churn Prediction

## Objective
Predict which telecom customers are likely to leave
and help retention teams prioritize customer support.

## Technologies
- Python
- Pandas
- Scikit-learn
- Logistic Regression
- Random Forest
- Streamlit
- n8n
- Google Sheets
- Google Drive

## Dataset
IBM Telco Customer Churn Dataset
https://github.com/IBM/telco-customer-churn-on-icp4d

## Workflow
1. Load and clean customer data
2. Perform exploratory data analysis
3. Split data into training, validation and test sets
4. Train Logistic Regression and Random Forest
5. Compare models using Average Precision
6. Generate customer churn risk scores
7. Save predictions as CSV
8. Sync reports through Google Drive and n8n
9. Display results in Streamlit

## Model Results
Selected Model: Logistic Regression

| Metric | Test Result |
|--------|------------|
| Accuracy | 78.9% |
| Precision | 61.9% |
| Recall | 52.7% |
| Average Precision | 62.2% |

## Dashboard
The Streamlit dashboard provides:
- Total customers
- High, medium and low risk counts
- Risk distribution chart
- Customer risk filter
- CSV download

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Generate the report:

    python main.py

Start the dashboard:

    python -m streamlit run app.py

## Limitations
The project uses historical sample data.
Weekly execution demonstrates report automation.
Real future predictions require new customer data
and validation against later churn outcomes.

## Author
Sivapriyal