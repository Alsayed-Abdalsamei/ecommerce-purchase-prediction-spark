# -*- coding: utf-8 -*-
"""
Big Data E-Commerce Dashboard — Flask API
Run: python app.py
Then open index.html in browser
"""

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import os, shutil, threading, time

app = Flask(__name__)
CORS(app)  # Allow frontend to call API

# ─── Global State ─────────────────────────────────────────────────────────────
pipeline_state = {
    "status": "idle",        # idle | running | done | error
    "step": 0,               # 0-5
    "log": [],
    "eda": {},
    "cleaning": {},
    "features": {},
    "models": [],
    "best_model": {},
    "prediction": {}
}
spark = None
df = None
df_clean = None
df_balanced = None
df_final = None
train_df = None
test_df = None
pipeline_model_obj = None
model_objects = {}

def log(msg):
    ts = time.strftime("%H:%M:%S")
    pipeline_state["log"].append(f"[{ts}] {msg}")
    print(f"[{ts}] {msg}")


# ─── /api/status ──────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status")
def get_status():
    return jsonify({
        "status": pipeline_state["status"],
        "step":   pipeline_state["step"],
        "log":    pipeline_state["log"][-50:]   # last 50 lines
    })


# ─── /api/upload  (POST — multipart/form-data) ───────────────────────────────
@app.route("/api/upload", methods=["POST"])
def upload():
    global spark, df

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    save_path = os.path.join(os.getcwd(), "uploaded_dataset.csv")
    f.save(save_path)
    log(f"File saved: {save_path}")

    # Init Spark
    try:
        import findspark; findspark.init()
        from pyspark.sql import SparkSession
        spark = (SparkSession.builder
                 .appName("ECommerce_BigData_Dashboard")
                 .config("spark.driver.memory", "4g")
                 .config("spark.sql.shuffle.partitions", "8")
                 .getOrCreate())
        log(f"Spark {spark.version} started")
    except Exception as e:
        return jsonify({"error": f"Spark init failed: {e}"}), 500

    # Load CSV
    try:
        df = spark.read.csv(save_path, header=True, inferSchema=True)
        total  = df.count()
        ncols  = len(df.columns)
        schema = [(n, t) for n, t in df.dtypes]
        log(f"Loaded {total:,} records × {ncols} columns")
    except Exception as e:
        return jsonify({"error": f"CSV load failed: {e}"}), 500

    # Quick EDA
    from pyspark.sql.functions import col, count, when, countDistinct, round as spark_round
    missing = {}
    for c in df.columns:
        n = df.filter(col(c).isNull()).count()
        missing[c] = {"count": n, "pct": round(n / total * 100, 2)}

    event_rows = (df.groupBy("event_type").count()
                    .withColumn("pct", spark_round(col("count") / total * 100, 2))
                    .orderBy("count", ascending=False)
                    .collect())
    event_dist = [{"type": r["event_type"], "count": r["count"], "pct": float(r["pct"])} for r in event_rows]

    price_stats_row = df.select("price").describe().collect()
    price_stats = {r["summary"]: float(r["price"]) if r["price"] else 0 for r in price_stats_row}

    top_brands = (df.groupBy("brand").count()
                    .orderBy("count", ascending=False)
                    .limit(10).collect())
    brands = [{"brand": r["brand"] or "unknown", "count": r["count"]} for r in top_brands]

    top_cats = (df.filter(col("category_code").isNotNull())
                  .groupBy("category_code").count()
                  .orderBy("count", ascending=False)
                  .limit(10).collect())
    cats = [{"cat": r["category_code"], "count": r["count"]} for r in top_cats]

    unique_vals = {}
    for c in ["event_type", "brand", "category_code", "user_id", "product_id"]:
        if c in df.columns:
            unique_vals[c] = df.select(countDistinct(col(c))).collect()[0][0]

    pipeline_state["eda"] = {
        "totalRecords": total,
        "numColumns":   ncols,
        "schema":       schema,
        "missing":      missing,
        "eventDist":    event_dist,
        "priceStats":   price_stats,
        "topBrands":    brands,
        "topCategories": cats,
        "uniqueValues": unique_vals
    }
    pipeline_state["step"]   = 1
    pipeline_state["status"] = "eda_done"
    log("EDA complete")
    return jsonify(pipeline_state["eda"])


# ─── /api/clean ───────────────────────────────────────────────────────────────
@app.route("/api/clean", methods=["POST"])
def clean():
    global df, df_clean, df_balanced

    if df is None:
        return jsonify({"error": "Upload dataset first"}), 400

    from pyspark.sql.functions import col, round as spark_round

    log("Starting data cleaning…")
    before = df.count()

    # Deduplicate
    df_clean = df.dropDuplicates()
    after_dedup = df_clean.count()
    dupes = before - after_dedup
    log(f"Duplicates removed: {dupes:,}")

    # Fill nulls
    df_clean = df_clean.fillna({"category_code": "unknown", "brand": "unknown"})

    # Price filter
    df_clean = df_clean.filter(col("price") > 0)
    after_price = df_clean.count()
    log(f"After price filter: {after_price:,}")

    # Create label
    from pyspark.sql.functions import when
    df_clean = df_clean.withColumn("label", when(col("event_type") == "purchase", 1).otherwise(0))

    # Balance 1:5
    purchase_df     = df_clean.filter(col("label") == 1)
    non_purchase_df = df_clean.filter(col("label") == 0)
    p_count  = purchase_df.count()
    np_count = non_purchase_df.count()
    ratio    = p_count * 5 / np_count
    np_sampled  = non_purchase_df.sample(False, ratio, seed=42)
    df_balanced = purchase_df.union(np_sampled).orderBy("event_time")
    balanced_total = df_balanced.count()

    label_dist = (df_balanced.groupBy("label").count()
                             .withColumn("pct", spark_round(col("count") / balanced_total * 100, 2))
                             .collect())

    result = {
        "beforeRecords":  before,
        "afterDedup":     after_dedup,
        "dupesRemoved":   dupes,
        "afterPrice":     after_price,
        "purchaseCount":  p_count,
        "nonPurchase":    np_count,
        "balancedTotal":  balanced_total,
        "labelDist": [{"label": r["label"], "count": r["count"], "pct": float(r["pct"])} for r in label_dist],
        "steps": [
            {"step": 1, "name": "Remove duplicates",       "result": f"{dupes:,} duplicates removed"},
            {"step": 2, "name": "Fill missing values",     "result": "brand & category_code → 'unknown'"},
            {"step": 3, "name": "Filter price > 0",        "result": f"{before - after_price:,} invalid rows removed"},
            {"step": 4, "name": "Create binary label",     "result": "purchase=1, other=0"},
            {"step": 5, "name": "Undersample 1:5 ratio",   "result": f"Balanced to {balanced_total:,} records"}
        ]
    }
    pipeline_state["cleaning"] = result
    pipeline_state["step"]     = 2
    pipeline_state["status"]   = "cleaned"
    log("Cleaning complete")
    return jsonify(result)


# ─── /api/features ────────────────────────────────────────────────────────────
@app.route("/api/features", methods=["POST"])
def features():
    global df_balanced, df_final, train_df, test_df, pipeline_model_obj

    if df_balanced is None:
        return jsonify({"error": "Run cleaning first"}), 400

    from pyspark.sql.functions import col, hour, dayofweek, month, log1p, split, when
    from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
    from pyspark.ml import Pipeline

    log("Feature engineering…")

    # Time features
    df_feat = (df_balanced
               .withColumn("hour",        hour(col("event_time")))
               .withColumn("day_of_week", dayofweek(col("event_time")))
               .withColumn("month",       month(col("event_time")))
               .withColumn("main_category",
                           when(col("category_code") == "unknown", "unknown")
                           .otherwise(split(col("category_code"), "\\.").getItem(0)))
               .withColumn("price_log",   log1p(col("price"))))
    log("Time & price features created")

    # ML Pipeline
    cat_cols     = ["brand", "main_category"]
    indexed_cols = [c + "_idx" for c in cat_cols]
    encoded_cols = [c + "_enc" for c in cat_cols]
    num_cols     = ["price_log", "hour", "day_of_week", "month"]

    indexers  = [StringIndexer(inputCol=c, outputCol=i, handleInvalid="keep")
                 for c, i in zip(cat_cols, indexed_cols)]
    encoders  = [OneHotEncoder(inputCol=i, outputCol=e)
                 for i, e in zip(indexed_cols, encoded_cols)]
    assembler = VectorAssembler(inputCols=num_cols + encoded_cols, outputCol="features_raw")
    scaler    = StandardScaler(inputCol="features_raw", outputCol="features",
                               withMean=False, withStd=True)

    preprocessing_pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler])
    log("Fitting preprocessing pipeline…")
    pipeline_model_obj = preprocessing_pipeline.fit(df_feat)
    df_prepared = pipeline_model_obj.transform(df_feat)

    feature_size = df_prepared.select("features").first()[0].size
    df_final = df_prepared.select("features", "label")
    train_df, test_df = df_final.randomSplit([0.8, 0.2], seed=42)
    train_df.cache(); test_df.cache()

    train_count = train_df.count()
    test_count  = test_df.count()
    log(f"Feature vector: {feature_size} dims | Train: {train_count:,} | Test: {test_count:,}")

    result = {
        "newFeatures": [
            {"name": "hour",          "description": "Hour of event (0–23)"},
            {"name": "day_of_week",   "description": "Day of week (1–7)"},
            {"name": "month",         "description": "Month (1–12)"},
            {"name": "main_category", "description": "Primary product category"},
            {"name": "price_log",     "description": "Log1p transformed price"},
            {"name": "label",         "description": "Binary: 1=purchase, 0=other"}
        ],
        "encodingSteps":       ["StringIndexer", "OneHotEncoder", "VectorAssembler", "StandardScaler"],
        "featureVectorSize":   feature_size,
        "trainSize":           train_count,
        "testSize":            test_count
    }
    pipeline_state["features"] = result
    pipeline_state["step"]     = 3
    pipeline_state["status"]   = "features_done"
    log("Feature engineering complete")
    return jsonify(result)


# ─── /api/train ───────────────────────────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train():
    global train_df, test_df, model_objects

    if train_df is None:
        return jsonify({"error": "Run feature engineering first"}), 400

    from pyspark.ml.classification import (DecisionTreeClassifier,
                                           MultilayerPerceptronClassifier,
                                           GBTClassifier)
    from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                       MulticlassClassificationEvaluator)

    feature_size = pipeline_state["features"].get("featureVectorSize", 1808)
    results = []

    def eval_model(preds, name):
        b_eval = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
        m_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
        auc  = round(b_eval.evaluate(preds), 4)
        acc  = round(m_eval.evaluate(preds, {m_eval.metricName: "accuracy"}), 4)
        f1   = round(m_eval.evaluate(preds, {m_eval.metricName: "f1"}), 4)
        prec = round(m_eval.evaluate(preds, {m_eval.metricName: "weightedPrecision"}), 4)
        rec  = round(m_eval.evaluate(preds, {m_eval.metricName: "weightedRecall"}), 4)
        log(f"{name} → AUC={auc} | Acc={acc} | F1={f1}")
        return {"Model": name, "AUC": auc, "Accuracy": acc, "F1": f1,
                "Precision": prec, "Recall": rec}

    # Decision Tree
    log("Training Decision Tree (maxDepth=10)…")
    dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", maxDepth=10, seed=42)
    dt_model = dt.fit(train_df)
    model_objects["dt"] = dt_model
    results.append(eval_model(dt_model.transform(test_df), "Decision Tree"))

    # MLP
    log(f"Training MLP [{feature_size}→128→64→2] (maxIter=50)…")
    mlp = MultilayerPerceptronClassifier(
        featuresCol="features", labelCol="label",
        layers=[feature_size, 128, 64, 2], maxIter=50, blockSize=128, seed=42)
    mlp_model = mlp.fit(train_df)
    model_objects["mlp"] = mlp_model
    results.append(eval_model(mlp_model.transform(test_df), "MLP (Neural Network)"))

    # GBT
    log("Training GBT (maxIter=50, maxDepth=8)…")
    gbt = GBTClassifier(featuresCol="features", labelCol="label",
                        maxIter=50, maxDepth=8, seed=42)
    gbt_model = gbt.fit(train_df)
    model_objects["gbt"] = gbt_model
    results.append(eval_model(gbt_model.transform(test_df), "GBT (XGBoost substitute)"))

    # Best model
    best = max(results, key=lambda x: x["AUC"])
    log(f"Best model: {best['Model']} (AUC={best['AUC']})")

    # Save best model
    key_map = {"Decision Tree": "dt", "MLP (Neural Network)": "mlp",
               "GBT (XGBoost substitute)": "gbt"}
    save_path = os.path.join(os.getcwd(), "best_model")
    if os.path.exists(save_path): shutil.rmtree(save_path)
    model_objects[key_map[best["Model"]]].write().overwrite().save(save_path)
    log(f"Best model saved to: {save_path}")

    pipeline_state["models"]     = results
    pipeline_state["best_model"] = best
    pipeline_state["step"]       = 4
    pipeline_state["status"]     = "trained"
    return jsonify({"results": results, "best": best})


# ─── /api/predict  (POST JSON) ────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    global pipeline_model_obj, model_objects

    if not model_objects or pipeline_model_obj is None:
        return jsonify({"error": "Train models first"}), 400

    body      = request.get_json()
    price     = float(body.get("price", 100))
    brand     = body.get("brand", "samsung")
    category  = body.get("category", "electronics")
    hour_val  = int(body.get("hour", 14))
    day_val   = int(body.get("day", 3))
    month_val = int(body.get("month", 11))

    import math
    from pyspark.sql import Row
    from pyspark.sql.functions import lit

    price_log = math.log1p(price)

    # Build a one-row DataFrame matching training schema
    row = Row(price=float(price), brand=brand,
              category_code=category + ".unknown",
              event_time=None, event_type="view",
              user_id=0, product_id=0, user_session="x",
              hour=hour_val, day_of_week=day_val, month=month_val,
              main_category=category, price_log=price_log, label=0)

    schema_df = spark.createDataFrame([row])
    prepared  = pipeline_model_obj.transform(schema_df)

    best_key = {"Decision Tree": "dt", "MLP (Neural Network)": "mlp",
                "GBT (XGBoost substitute)": "gbt"}.get(
                    pipeline_state["best_model"].get("Model", ""), "gbt")

    best_obj  = model_objects.get(best_key)
    pred_df   = best_obj.transform(prepared)
    row_out   = pred_df.select("prediction", "probability").first()

    pred       = int(row_out["prediction"])
    prob_vec   = row_out["probability"]
    prob_buy   = round(float(prob_vec[1]), 4)
    prob_nobuy = round(float(prob_vec[0]), 4)
    confidence = "High" if max(prob_buy, prob_nobuy) > 0.8 else "Medium" if max(prob_buy, prob_nobuy) > 0.65 else "Low"

    result = {
        "prediction":   pred,
        "label":        "PURCHASE" if pred == 1 else "NO PURCHASE",
        "probability":  {"purchase": prob_buy, "noPurchase": prob_nobuy},
        "confidence":   confidence,
        "model_used":   pipeline_state["best_model"].get("Model", ""),
        "input":        body
    }
    pipeline_state["prediction"] = result
    pipeline_state["step"]       = 5
    pipeline_state["status"]     = "predicted"
    log(f"Prediction: {result['label']} (confidence={confidence})")
    return jsonify(result)


# ─── /api/eda / cleaning / features / models  (GET cached) ───────────────────
@app.route("/api/eda")
def get_eda():       return jsonify(pipeline_state["eda"])

@app.route("/api/cleaning")
def get_cleaning():  return jsonify(pipeline_state["cleaning"])

@app.route("/api/features_info")
def get_features():  return jsonify(pipeline_state["features"])

@app.route("/api/models")
def get_models():
    return jsonify({"results": pipeline_state["models"],
                    "best":    pipeline_state["best_model"]})


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Big Data Dashboard — Flask API")
    print("  http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, port=5000, threaded=True)
