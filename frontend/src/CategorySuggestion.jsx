
import { useRef, useState } from "react";
import "./CategorySuggestion.css";

function CategorySuggestion({
  complaintText,
  apiUrl,
  onCategorySelect
}) {
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [predictedFor, setPredictedFor] = useState("");

  // Prevent older API responses from replacing newer predictions.
  const requestId = useRef(0);

  const trimmedComplaint = complaintText.trim();

  // Only show a prediction for the current complaint text.
  const visiblePrediction =
    predictedFor === trimmedComplaint ? prediction : null;

  async function handlePrediction() {
    if (trimmedComplaint.length < 5) {
      setError("Please enter at least 5 characters.");
      setPrediction(null);
      setPredictedFor("");
      return;
    }

    const currentRequestId = ++requestId.current;

    setLoading(true);
    setError("");
    setPrediction(null);
    setPredictedFor("");

    try {
      const response = await fetch(`${apiUrl}/predict-category`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          complaint: trimmedComplaint
        })
      });

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.detail || "Unable to predict category."
        );
      }

      if (currentRequestId !== requestId.current) {
        return;
      }

      setPrediction(result);
      setPredictedFor(trimmedComplaint);
    } catch (err) {
      if (currentRequestId === requestId.current) {
        setError(err.message);
      }
    } finally {
      if (currentRequestId === requestId.current) {
        setLoading(false);
      }
    }
  }

  function handleAcceptSuggestion() {
    if (visiblePrediction) {
      onCategorySelect(visiblePrediction.predicted_category);
    }
  }

  const sortedScores = visiblePrediction
    ? Object.entries(visiblePrediction.category_scores).sort(
        (a, b) => Number(b[1]) - Number(a[1])
      )
    : [];

  return (
    <div className="category-suggestion">
      <div className="suggestion-heading">
        <div className="suggestion-title">
          <div className="ai-icon">✦</div>

          <div>
            <h3>AI Category Assistant</h3>
            <p>
              Let AI analyze your complaint and suggest the most
              relevant category.
            </p>
          </div>
        </div>

        <span className="ai-label">ML POWERED</span>
      </div>

      <button
        type="button"
        className="predict-button"
        onClick={handlePrediction}
        disabled={loading || trimmedComplaint.length < 5}
      >
        {loading ? (
          <>
            <span className="button-spinner"></span>
            Analyzing complaint...
          </>
        ) : (
          <>
            <span>✦</span>
            Suggest Category using AI
          </>
        )}
      </button>

      {trimmedComplaint.length > 0 &&
        trimmedComplaint.length < 5 && (
          <p className="prediction-hint">
            Enter at least 5 characters to enable AI prediction.
          </p>
        )}

      {error && (
        <div className="prediction-error" role="alert">
          <span>!</span>
          {error}
        </div>
      )}

      {visiblePrediction && (
        <div className="prediction-result">
          <div className="prediction-result-header">
            <div>
              <span className="result-label">AI SUGGESTION</span>
              <h4>Recommended Category</h4>
            </div>

            <span className="result-check">✓</span>
          </div>

          <div className="prediction-main">
            <div>
              <p className="predicted-category">
                {visiblePrediction.predicted_category}
              </p>

              <p className="prediction-score">
                Top model score:{" "}
                <strong>
                  {visiblePrediction.confidence_percent}%
                </strong>
              </p>
            </div>

            <button
              type="button"
              className="accept-category-button"
              onClick={handleAcceptSuggestion}
            >
              Accept Suggestion
              <span> →</span>
            </button>
          </div>

          <div className="category-scores">
            <div className="scores-heading">
              <h5>Category-wise Scores</h5>
              <span>Sorted by score</span>
            </div>

            {sortedScores.map(([category, score]) => (
              <div className="category-score-row" key={category}>
                <div className="score-label">
                  <span>{category}</span>
                  <strong>{Number(score).toFixed(2)}%</strong>
                </div>

                <div className="score-track">
                  <div
                    className={
                      category === visiblePrediction.predicted_category
                        ? "score-fill score-fill-highlight"
                        : "score-fill"
                    }
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, Number(score))
                      )}%`
                    }}
                  ></div>
                </div>
              </div>
            ))}
          </div>

          <div className="prediction-disclaimer">
            <span>ⓘ</span>
            These are model-generated scores, not guaranteed measures
            of correctness. Please review the suggestion before
            submitting your complaint.
          </div>
        </div>
      )}
    </div>
  );
}

export default CategorySuggestion;
