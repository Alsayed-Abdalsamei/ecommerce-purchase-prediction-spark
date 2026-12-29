# 🛒 E-Commerce Purchase Prediction with Spark

An end-to-end PySpark pipeline that predicts purchases from online store events, controlled step by step from a web dashboard.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-4.1-E25A1C?logo=apachespark&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask&logoColor=white)
![Chart.js](https://img.shields.io/badge/Chart.js-dashboard-FF6384?logo=chartdotjs&logoColor=white)

![Model training page comparing three models](docs/images/model-training.png)

## Features

- **Six guided steps:** upload, explore, clean, engineer features, train and predict.
- **Distributed processing:** every data step and model runs on Spark.
- **Three models compared:** Decision Tree, neural network and Gradient Boosted Trees. The one with the best AUC is saved.
- **Interactive charts and live logs** while the pipeline runs.

## Results

The notebook processed **996,612 events**. The test set has 20,640 records.

| Model | AUC | Accuracy | Weighted F1 |
|---|---:|---:|---:|
| **Gradient Boosted Trees** | **0.730** | 83.8% | 76.8% |
| Neural network (MLP) | 0.648 | 83.7% | 76.3% |
| Decision Tree | 0.515 | 83.7% | 77.1% |

**AUC is the number to compare.** After balancing, 83.35% of records are non-purchases, so always answering "no purchase" would already reach about that accuracy.

## Screenshots

**Data cleaning**

![Data cleaning page](docs/images/data-cleaning.png)

**Exploration, using the 100-row sample in this repository**

![Exploration page](docs/images/eda-sample.png)

**Exploration of the full dataset, from the notebook**

![Charts of events, prices, brands and categories](docs/images/eda-full-dataset.png)

*The training and cleaning screenshots show the notebook's recorded full-dataset results in the dashboard.*

## How it works

| Step | What happens |
|---|---|
| Clean | Remove 35 duplicates, fill missing brands and categories, drop prices of 0 |
| Label | `purchase` = 1, `view` and `cart` = 0 |
| Balance | Purchases are 1.74% of events, so non-purchases are undersampled to 1:5 (104,249 records) |
| Features | Hour, weekday, month, main category, brand and log price, encoded into 1,808 values |
| Train | 80/20 split, three Spark ML models |

## Getting started

You need Python 3 and **Java 17 or 21** (for Spark 4).

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000>, upload a CSV and follow the steps.

### Data

The CSV needs these columns:

```text
event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session
```

The included `part-00000-….csv` has only 100 rows and **no purchases**. It works for the exploration step, but training needs a larger file that contains `purchase` events.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/upload` | Upload a CSV and explore it |
| `POST` | `/api/clean` | Clean, label and balance |
| `POST` | `/api/features` | Build features and split the data |
| `POST` | `/api/train` | Train and compare the models |
| `POST` | `/api/predict` | Predict one event |
| `GET` | `/api/status` | Current step and logs |

Run them in this order, because each step uses the previous result. Example body for `/api/predict`:

```json
{"price": 250, "brand": "samsung", "category": "electronics", "hour": 14, "day": 3, "month": 11}
```

## Project structure

```text
├── app.py                     # Flask API and Spark pipeline
├── Big_Data_Project.ipynb     # Full analysis and training
├── templates/index.html       # Dashboard
├── part-00000-….csv           # 100-row sample
├── docs/images/               # README images
└── requirements.txt
```

## Limitations

- Predicted probabilities reflect the balanced data, not the real 1.74% purchase rate.
- The pipeline state lives in memory, so it supports one user at a time and resets on restart.
