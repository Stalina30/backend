from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# 🔹 Import modules
from modules.sop import process_sop
from modules.fft import extract_signatures
from modules.dataset_builder import build_dataset
from modules.ocsvm_model import run_ocsvm
from modules.dbscan_model import run_dbscan
from modules.evaluation import compute_metrics
from modules.compare_models import compare_models

app = Flask(__name__)
CORS(app)

# ✅ Home route
@app.route('/')
def home():
    return "Flask Backend Running Successfully 🚀"

# 🔹 Module 1
@app.route('/module1', methods=['GET'])
def module1():
    try:
        stokes_data = np.random.rand(2000, 3)
        result = process_sop(stokes_data)

        return jsonify({
            "status": "success",
            "npsv_length": result["npsv_length"],
            "segments_shape": list(result["segments_shape"]),
            "npsv": result["npsv"].tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Module 2
@app.route('/module2', methods=['GET'])
def module2():
    try:
        stokes_data = np.random.rand(2000, 3)

        sop_result = process_sop(stokes_data)
        segments = sop_result["segments"]

        signatures = extract_signatures(segments)
        flat_data = signatures.flatten()

        return jsonify({
            "status": "success",
            "length": len(flat_data),
            "data": flat_data.tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Module 3 (Dataset Builder)
@app.route('/module3', methods=['GET'])
def module3():
    try:
        stokes_data = np.random.rand(100000, 3)

        sop_result = process_sop(stokes_data)
        segments = sop_result["segments"]

        signatures = extract_signatures(segments)
        dataset = build_dataset(signatures)

        return jsonify({
            "status": "success",
            "train_size": dataset["train_size"],
            "test_size": dataset["test_size"],
            "y_test": dataset["y_test"].tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Module 4 (OCSVM)
@app.route('/module4', methods=['GET'])
def module4():
    try:
        stokes_data = np.random.rand(100000, 3)

        sop_result = process_sop(stokes_data)
        segments = sop_result["segments"]

        signatures = extract_signatures(segments)
        dataset = build_dataset(signatures)

        X_train = dataset["X_train"]
        X_test = dataset["X_test"]
        y_test = dataset["y_test"]

        predictions, accuracy = run_ocsvm(X_train, X_test, y_test)

        return jsonify({
            "status": "success",
            "test_size": len(y_test),
            "accuracy": float(accuracy),
            "predictions": predictions.tolist(),
            "actual": y_test.tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Module 5 (DBSCAN)
@app.route('/module5', methods=['GET'])
def module5():
    try:
        stokes_data = np.random.rand(100000, 3)

        sop_result = process_sop(stokes_data)
        segments = sop_result["segments"]

        signatures = extract_signatures(segments)
        dataset = build_dataset(signatures)

        X_test = dataset["X_test"]
        y_test = dataset["y_test"]

        predictions, labels, f1 = run_dbscan(X_test, y_test)

        return jsonify({
            "status": "success",
            "test_size": len(y_test),
            "f1_score": float(f1),
            "predictions": predictions.tolist(),
            "actual": y_test.tolist(),
            "clusters": labels.tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Module 6 (Evaluation)
@app.route('/module6', methods=['GET'])
def module6():
    try:
        stokes_data = np.random.rand(100000, 3)

        sop_result = process_sop(stokes_data)
        segments = sop_result["segments"]

        signatures = extract_signatures(segments)
        dataset = build_dataset(signatures)

        X_train = dataset["X_train"]
        X_test = dataset["X_test"]
        y_test = dataset["y_test"]

        ocsvm_preds, _ = run_ocsvm(X_train, X_test, y_test)
        db_preds, db_labels, _ = run_dbscan(X_test, y_test)

        ocsvm_metrics = compute_metrics(y_test, ocsvm_preds)
        dbscan_metrics = compute_metrics(y_test, db_preds)

        return jsonify({
            "status": "success",
            "test_size": len(y_test),

            "ocsvm": {
                "metrics": ocsvm_metrics,
                "predictions": ocsvm_preds.tolist()
            },

            "dbscan": {
                "metrics": dbscan_metrics,
                "predictions": db_preds.tolist(),
                "clusters": db_labels.tolist()
            },

            "actual": y_test.tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# 🔹 Compare Models
@app.route('/compare', methods=['POST'])
def compare():
    try:
        print("🚀 Compare API started")

        # 🔹 Step 1: Generate data
        stokes_data = np.random.rand(5000, 3)

        # 🔹 Step 2: SOP
        sop_result = process_sop(stokes_data)

        if sop_result is None or "segments" not in sop_result:
            raise Exception("SOP failed: segments missing")

        segments = sop_result["segments"]

        if segments is None or len(segments) == 0:
            raise Exception("Segments are empty")

        print("✅ Segments shape:", segments.shape)

        # 🔹 Step 3: FFT
        signatures = extract_signatures(segments)

        if signatures is None or len(signatures) == 0:
            raise Exception("FFT failed: signatures empty")

        print("✅ Signatures shape:", signatures.shape)

        # 🔹 Step 4: Dataset
        dataset = build_dataset(signatures)

        if dataset is None:
            raise Exception("Dataset creation failed")

        print("✅ Dataset ready")

        # 🔹 Step 5: Compare
        results = compare_models(dataset)

        return jsonify({
            "status": "success",
            "results": results
        })

    except Exception as e:
        print("❌ ERROR:", str(e))
        return jsonify({
            "status": "error",
            "message": str(e)
        })

if __name__ == "__main__":
    app.run(debug=True)