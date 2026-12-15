
from ml_service import predict_category

# ==========================================
# TEST COMPLAINT
# ==========================================

complaint = (
    "The campus Wi-Fi keeps disconnecting "
    "during online classes."
)


# ==========================================
# CALL ML SERVICE
# ==========================================

result = predict_category(complaint)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== FIXMYCAMPUS ML TEST ==========")

print("\nComplaint:")
print(complaint)

print("\nPredicted Category:")
print(result["predicted_category"])

print("\nHighest Model Score:")
print(result["confidence_percent"], "%")

print("\nAll Category Scores:")

for category, score in result["category_scores"].items():

    print(f"{category}: {score}%")
