print("Trustworthy AI Project Initialized")

# Predictor set X: thalach, oldpeak, exang, cp, sex, age, slope
# form pca mainly or regularization to see if thalach and oldpeak are predictive, logistic regression, decision tree, after build a more complex random forest
# Target: num
# age, sex readily available upon registration so low penalty of inclusion
# thalach, oldpeak, exang, and slope come from exercise stress test, so we set a prediction time after its conduction
# thalach lower values are higher risk, oldpeak higher values are higher risk
# thalach, oldpeak, exang, cp, sex, age, slope have clear association with prediction
# restecg: category 1 only has 4 patients so number is not large enough to be a strong predictor
# redundancies: age and thalach overlap (r= -0.39)
# fbs: weak correlation: ~.03, so can exclude
# Prediction time: The model predicts heart disease for a patient who has had a resting exam,
# basic labs and an exercise stress test before coronary angiography.