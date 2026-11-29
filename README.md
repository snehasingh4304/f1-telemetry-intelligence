F1 Telemetry Intelligence

An interactive Formula 1 telemetry analytics platform built with Python and Streamlit. The project transforms lap-level telemetry into driver performance insights, braking intelligence and visual analytics.

Features

Telemetry Analytics

* Session-level telemetry exploration.
* Driver performance summaries and comparisons.
* Lap-by-lap speed and braking analysis.
* Speed, throttle, brake, RPM and gear visualisations.
* Circuit position and track visualisation.

Braking Intelligence

* Braking event detection and analysis.
* Braking intensity and deceleration analysis.
* Braking behaviour comparisons.
* Driver braking consistency analysis.
* Braking profiles and spatial analysis.

Session Management

* Local session dataset discovery.
* OpenF1 session discovery for seasons from 2023 onward.
* Driver and lap discovery for supported sessions.
* Telemetry download and preprocessing workflow.
* Session-level feature aggregation.

AI and Machine Learning Modules

The project includes modules for braking intelligence, driver behaviour analysis, clustering, interpretation and conversational analytics.

Technology Stack

* Python
* Streamlit
* Pandas and NumPy
* Plotly and Matplotlib
* Scikit-learn
* SciPy
* XGBoost
* FastF1
* OpenF1 API

Project Structure

f1-telemetry-intelligence/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── features/
│   ├── processed/
│   ├── raw/
│   └── cache/
│
├── src/
│   ├── ai/
│   ├── analytics/
│   ├── dashboard/
│   ├── ingestion/
│   ├── models/
│   ├── preprocessing/
│   └── visualization/
│
└── .gitignore

Run Locally

Clone the repository:

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd f1-telemetry-intelligence

Create and activate a virtual environment:

python -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

Launch the dashboard:

streamlit run app.py

Data

The repository includes processed feature datasets and session aggregates for selected Formula 1 sessions.

Raw telemetry and cache files are excluded from version control.

Additional session discovery and telemetry ingestion use the OpenF1 API. Processing new sessions may require additional time and API availability.

Deployment

The dashboard is designed for deployment using Streamlit Community Cloud.

The application entry point is app.py, and dependencies are specified in requirements.txt.

Data Sources

* OpenF1 API
* FastF1

Project Status

The dashboard includes working telemetry visualisations, driver analytics, braking intelligence and local session datasets. Additional session ingestion and processing capabilities are under development.

License

Add an appropriate license before distributing or reusing this project.