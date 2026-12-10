import os
import json
import numpy as np
from tensorflow import keras
from utils.config import (
    MODELS_DIR,
    SIAMESE_MODEL_PATH,
    BATCH_SIZE,
    EPOCHS,
)
from utils.data_loader import split_writers, generate_pairs_for_writers
from models.svm_model import train_svm_baseline, predict_svm_pair
from models.siamese_net import build_siamese_model
from evaluation.metrics import (
    compute_biometric_metrics,
    find_optimal_eer_threshold,
    save_evaluation_plots,
)


def main():
    print("=" * 65)
    print("   SIGNATURE ANALYZER — END-TO-END AI TRAINING & EVALUATION")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Writer-Disjoint Dataset Split & Pair Generation
    # ---------------------------------------------------------
    print("\n[STEP 1] Writers ko Train / Validation / Test mein split kiya ja raha hai...")
    train_writers, val_writers, test_writers = split_writers(seed=42)
    print(f"Writers Count -> Train: {len(train_writers)} | Val: {len(val_writers)} | Test: {len(test_writers)}")

    Xa_train, Xb_train, y_train = generate_pairs_for_writers(train_writers, max_pairs_per_writer=25)
    Xa_val, Xb_val, y_val = generate_pairs_for_writers(val_writers, max_pairs_per_writer=25)
    Xa_test, Xb_test, y_test = generate_pairs_for_writers(test_writers, max_pairs_per_writer=25)

    print(f"Generated Pairs -> Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

    # ---------------------------------------------------------
    # 2. Train Classical ML Baseline (HOG + Hu Moments + SVM)
    # ---------------------------------------------------------
    print("\n[STEP 2] Classical ML Baseline (HOG + SVM) train ho raha hai...")
    svm_clf, scaler = train_svm_baseline(Xa_train, Xb_train, y_train)
    svm_test_scores = np.array([
        predict_svm_pair(Xa_test[i], Xb_test[i], svm_clf, scaler)
        for i in range(len(y_test))
    ])
    svm_metrics = compute_biometric_metrics(y_test, svm_test_scores, threshold=0.50)

    # ---------------------------------------------------------
    # 3. Train Deep Learning Siamese Neural Network
    # ---------------------------------------------------------
    print("\n[STEP 3] Deep Learning Siamese Neural Network train ho raha hai...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    siamese_model = build_siamese_model()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=SIAMESE_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = siamese_model.fit(
        [Xa_train, Xb_train],
        y_train,
        validation_data=([Xa_val, Xb_val], y_val),
        batch_size=min(BATCH_SIZE, len(y_train)),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure final best model saved
    siamese_model.save(SIAMESE_MODEL_PATH)
    print(f"[SIAMESE] Trained model saved -> {SIAMESE_MODEL_PATH}")

    # ---------------------------------------------------------
    # 4. Optimal Threshold Tuning (Validation Set EER)
    # ---------------------------------------------------------
    print("\n[STEP 4] Biometric Decision Threshold optimize kiya ja raha hai (EER)...")
    val_distances = siamese_model.predict([Xa_val, Xb_val], verbose=0).flatten()
    val_sim_scores = np.exp(-val_distances)
    optimal_threshold, val_eer, _, _, _ = find_optimal_eer_threshold(y_val, val_sim_scores)

    # Optimal threshold ko JSON file mein save karein taake Streamlit UI automatically use kare
    threshold_file = os.path.join(MODELS_DIR, "threshold_config.json")
    with open(threshold_file, "w") as f:
        json.dump(
            {
                "optimal_threshold": round(optimal_threshold, 4),
                "validation_eer": round(val_eer, 4),
            },
            f,
            indent=4,
        )

    # ---------------------------------------------------------
    # 5. Final Evaluation on Unseen Test Writers
    # ---------------------------------------------------------
    print("\n[STEP 5] Unseen Test Writers par Final Security Evaluation...")
    test_distances = siamese_model.predict([Xa_test, Xb_test], verbose=0).flatten()
    siamese_test_scores = np.exp(-test_distances)

    siamese_metrics = compute_biometric_metrics(
        y_test, siamese_test_scores, threshold=optimal_threshold
    )

    # Save all comparison plots
    save_evaluation_plots(
        y_true=y_test,
        siamese_scores=siamese_test_scores,
        optimal_threshold=optimal_threshold,
        history=history,
        svm_scores=svm_test_scores,
    )

    # ---------------------------------------------------------
    # 6. Print Final Benchmark Comparison Table
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("   FINAL MODEL COMPARISON REPORT (UNSEEN TEST WRITERS)")
    print("=" * 65)
    print(f"Optimal Decision Threshold (EER-based) : {optimal_threshold:.4f}")
    print("-" * 65)
    print(f"{'Metric':<25} | {'Classical SVM':<16} | {'Siamese CNN':<16}")
    print("-" * 65)
    print(f"{'Accuracy':<25} | {svm_metrics['accuracy']*100:>14.2f}% | {siamese_metrics['accuracy']*100:>14.2f}%")
    print(f"{'FAR (False Accept Rate)':<25} | {svm_metrics['far']*100:>14.2f}% | {siamese_metrics['far']*100:>14.2f}%")
    print(f"{'FRR (False Reject Rate)':<25} | {svm_metrics['frr']*100:>14.2f}% | {siamese_metrics['frr']*100:>14.2f}%")
    print(f"{'Precision':<25} | {svm_metrics['precision']*100:>14.2f}% | {siamese_metrics['precision']*100:>14.2f}%")
    print(f"{'Recall (TAR)':<25} | {svm_metrics['recall']*100:>14.2f}% | {siamese_metrics['recall']*100:>14.2f}%")
    print(f"{'F1-Score':<25} | {svm_metrics['f1_score']*100:>14.2f}% | {siamese_metrics['f1_score']*100:>14.2f}%")
    print(f"{'ROC-AUC Score':<25} | {svm_metrics['auc']:>15.4f} | {siamese_metrics['auc']:>15.4f}")
    print("=" * 65)
    print("Evaluation graphs saved in 'evaluation/' folder!")


if __name__ == "__main__":
    main()