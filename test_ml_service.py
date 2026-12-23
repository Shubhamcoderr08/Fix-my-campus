
from ml_service import predict_category
from ml_pipeline.priority_service import predict_priority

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


wifi_complaints = [
    "I cannot connect to the campus Wi-Fi.",
    "My campus wifi keeps disconnecting during classes.",
    "WiFi is not working.",
]

for wifi_complaint in wifi_complaints:
    wifi_result = predict_category(wifi_complaint)
    assert wifi_result["predicted_category"] == "Wi-Fi", (
        f"Expected Wi-Fi for {wifi_complaint!r}, "
        f"got {wifi_result['predicted_category']!r}"
    )

fan_result = predict_category(
    "My classroom fan is broken. Which category should I select?"
)
assert fan_result["predicted_category"] == "Electrical", (
    "A broken classroom fan should be classified as Electrical."
)

priority_result = predict_priority(
    "The network is very slow throughout the business studies block "
    "and online lectures keep buffering.",
    "Wi-Fi"
)
assert priority_result["priority"] == "Medium", (
    "A campus-wide slow network complaint should retain its reviewed "
    "Medium priority label."
)

print("\nCategory and priority regression checks passed.")
