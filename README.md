# CAN Bus Intrusion Detection

Machine-learning intrusion detection for in-vehicle CAN-bus traffic: detects **DoS**, **Fuzzy**, **Gear-spoofing** and **RPM-spoofing** attacks.

## Contents
| Path | What it is |
|---|---|
| `CAN_IDS_preprocessing_EDA_models.ipynb` | Full pipeline: preprocessing of all 5 CSVs (~17.5M frames), EDA, training of 8 algorithms per attack dataset |
| `models/DoS_model.pkl`, `Fuzzy_model.pkl`, `Gear_model.pkl`, `RPM_model.pkl` | Best model for each attack dataset (+ `_model_info.json`) |
| `models/model_comparison.csv` | Scores of all 8 algorithms on each dataset |
| `app.py` | Streamlit app that runs the 4 detectors on a CAN log |
| `can_preprocess.py` | Preprocessing used by the app (same steps as the notebook) |
| `plots/` | EDA and evaluation charts |

## Results
| Model | Best algorithm | Test accuracy | False alarms on held-out normal traffic |
|---|---|---|---|
| DoS_model.pkl | Naive Bayes | 100.00% | 0% |
| Fuzzy_model.pkl | Extra Trees | 100.00% | 0% |
| Gear_model.pkl | Naive Bayes | 100.00% | 0% |
| RPM_model.pkl | Decision Tree | 100.00% | 0% |

Features: `ID, DLC, D0–D7`, time since previous frame, time since previous frame with the same ID, payload byte sum, number of non-zero bytes.

## Data
The CSV files are not included (each is 50–235 MB). Put them in the repository folder:
`normal_run_data.csv`, `DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`
(format: `Timestamp, ID, DLC, D0..D7, Label` with `R` = normal and `T` = injected frame).

## Run
```bash
pip install -r requirements.txt
streamlit run app.py          # web app at http://localhost:8501
jupyter notebook CAN_IDS_preprocessing_EDA_models.ipynb   # re-run the full pipeline
```
In the app you can analyse a slice of any of the dataset files or upload your own CAN log CSV.
