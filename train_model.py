import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'nasa.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'asteroid_model.pkl')

print("Loading data...")
df = pd.read_csv(DATA_PATH)



features = [
    'Est Dia in KM(min)',
    'Relative Velocity km per hr',
    'Miss Dist.(kilometers)',
    'Minimum Orbit Intersection',
    'Eccentricity',
    'Semi Major Axis',
    'Inclination',
    'Perihelion Distance',
    'Jupiter Tisserand Invariant'
]
target = 'Hazardous'

df = df.dropna(subset=features + [target])
X = df[features]
y = df[target].astype(int)

# dataset is imbalanced - way more safe than hazardous
safe_count = (y == 0).sum()
haz_count  = (y == 1).sum()
scale      = safe_count / haz_count
print(f"Safe: {safe_count}, Hazardous: {haz_count}, ratio: {scale:.1f}x")
print(f"Using scale_pos_weight to compensate\n")

# stratify=y makes sure both train and test have same safe/hazardous ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    scale_pos_weight=scale,
    random_state=42,
    eval_metric='logloss',
    early_stopping_rounds=20   # stops training if no improvement for 20 rounds
)

print("Training model...")
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred) * 100

print(f"\nAccuracy: {acc:.2f}%")
print("\nClassification Report (precision, recall, F1):")
print(classification_report(y_test, y_pred, target_names=['Safe', 'Hazardous']))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"  Correctly Safe     : {cm[0][0]}")
print(f"  False Alarm        : {cm[0][1]}")
print(f"  Missed Hazard      : {cm[1][0]}  <-- want this as low as possible")
print(f"  Caught Hazard      : {cm[1][1]}")

# 5 fold cross validation to make sure accuracy isnt just lucky split
print("\n5-Fold Cross Validation:")
cv_model = XGBClassifier(
    n_estimators=200, max_depth=8,
    learning_rate=0.05, scale_pos_weight=scale,
    random_state=42, eval_metric='logloss'
)
cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(cv_model, X, y, cv=cv, scoring='f1')
print(f"  F1 per fold : {[round(s, 3) for s in scores]}")
print(f"  Mean F1     : {scores.mean():.3f} +/- {scores.std():.3f}")


print("\n[IMPORTANT] Why is accuracy ~99%?")
print("NASA labels asteroids as hazardous using this rule:")
print("  diameter > 0.14 km AND minimum orbit intersection < 0.05 AU")
print("Our top 2 features are exactly those values.")
print("So the model is essentially re-learning NASAs own labelling rule.")
print("This explains the high accuracy. A harder problem would be")
print("predicting hazard WITHOUT using MOI as a feature.\n")

print("Feature importances:")
for name, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
    bar = "█" * int(imp * 40)
    print(f"  {name:40s} {bar} {imp:.3f}")

joblib.dump(
    {'model': model, 'accuracy': round(acc, 2), 'features': features},
    MODEL_PATH
)
print(f"\nDone. Model saved to {MODEL_PATH}")