
import { useState, useEffect } from "react";
import "./App.css";
import ChatAssistant from "./ChatAssistant.jsx";

const API_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const CATEGORY_OPTIONS = [
  "Electrical",
  "Infrastructure",
  "Cleanliness",
  "Water Supply",
  "Wi-Fi"
];

const LEGACY_CATEGORY_OPTIONS = ["Electricity", "Water", "Other"];

const STATUS_OPTIONS = [
  "Pending",
  "In Progress",
  "Resolved",
  "Rejected"
];

const INITIAL_FORM_DATA = {
  student_name: "",
  roll_number: "",
  complaint: "",
  location: "",
  category: ""
};

function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [activeView, setActiveView] = useState("dashboard");

  const [complaints, setComplaints] = useState([]);
  const [fetchLoading, setFetchLoading] = useState(true);
  const [fetchError, setFetchError] = useState("");

  const [updatingComplaintId, setUpdatingComplaintId] = useState(null);
  const [statusUpdateMessage, setStatusUpdateMessage] = useState("");
  const [statusUpdateError, setStatusUpdateError] = useState("");

  const [searchTerm, setSearchTerm] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [statusFilter, setStatusFilter] = useState("All");

  const [formData, setFormData] = useState(INITIAL_FORM_DATA);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);

  const [prediction, setPrediction] = useState(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState("");

  const [priorityPrediction, setPriorityPrediction] = useState(null);
  const [priorityPredictionLoading, setPriorityPredictionLoading] = useState(false);
  const [priorityPredictionError, setPriorityPredictionError] = useState("");

  // ---------------- FETCH COMPLAINTS ----------------

  async function fetchComplaints() {
    setFetchLoading(true);
    setFetchError("");

    try {
      const response = await fetch(`${API_URL}/complaints`);

      if (!response.ok) {
        throw new Error(
          `Unable to fetch complaints. Status: ${response.status}`
        );
      }

      const data = await response.json();
      const complaintList = Array.isArray(data)
        ? data
        : data.complaints;

      if (!Array.isArray(complaintList)) {
        throw new Error("Invalid API response format.");
      }

      setComplaints(complaintList);
    } catch (error) {
      console.error("Fetch Error:", error);
      setFetchError(error.message);
    } finally {
      setFetchLoading(false);
    }
  }

  useEffect(() => {
    let isMounted = true;

    async function loadComplaints() {
      try {
        const response = await fetch(`${API_URL}/complaints`);

        if (!response.ok) {
          throw new Error(
            `Unable to fetch complaints. Status: ${response.status}`
          );
        }

        const data = await response.json();
        const complaintList = Array.isArray(data)
          ? data
          : data.complaints;

        if (!Array.isArray(complaintList)) {
          throw new Error("API did not return a complaint list.");
        }

        if (isMounted) {
          setComplaints(complaintList);
          setFetchError("");
        }
      } catch (error) {
        console.error("Initial Fetch Error:", error);

        if (isMounted) {
          setFetchError(error.message);
        }
      } finally {
        if (isMounted) {
          setFetchLoading(false);
        }
      }
    }

    loadComplaints();

    return () => {
      isMounted = false;
    };
  }, []);

  // ---------------- HANDLE FORM INPUTS ----------------

  function handleChange(event) {
    const { name, value } = event.target;

    setFormData((previousData) => ({
      ...previousData,
      [name]: value
    }));

    if (name === "complaint") {
      setPrediction(null);
      setPredictionError("");
    }

    // A priority prediction depends on BOTH complaint text and the
    // student-selected category. Clear stale results when either changes.
    if (name === "complaint" || name === "category") {
      setPriorityPrediction(null);
      setPriorityPredictionError("");
    }
  }

  // ---------------- AI CATEGORY PREDICTION ----------------

  async function handlePredictCategory() {
    const complaintText = formData.complaint.trim();

    if (complaintText.length < 5) {
      setPrediction(null);
      setPredictionError(
        "Enter at least 5 characters in the complaint description first."
      );
      return;
    }

    if (complaintText.length > 1000) {
      setPrediction(null);
      setPredictionError(
        "Complaint description cannot exceed 1000 characters."
      );
      return;
    }

    setPredictionLoading(true);
    setPredictionError("");
    setPrediction(null);

    try {
      const response = await fetch(`${API_URL}/predict-category`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          complaint: complaintText
        })
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item) => item.msg).join(", ")
          : data.detail;

        throw new Error(
          detail || "Unable to predict complaint category."
        );
      }

      setPrediction({
        ...data,
        sourceComplaint: complaintText
      });
    } catch (error) {
      console.error("Category Prediction Error:", error);

      setPredictionError(
        error.message === "Failed to fetch"
          ? "Cannot connect to FastAPI. Check whether the backend is running."
          : error.message
      );
    } finally {
      setPredictionLoading(false);
    }
  }

  // ---------------- USE AI SUGGESTION ----------------

  function handleUsePrediction() {
    if (!prediction) return;

    setFormData((previousData) => ({
      ...previousData,
      category: prediction.predicted_category
    }));

    setMessage("");
  }

  // ---------------- AI PRIORITY PREDICTION ----------------

  async function handlePredictPriority() {
    const complaintText = formData.complaint.trim();
    const finalCategory = formData.category.trim();

    if (complaintText.length < 5) {
      setPriorityPrediction(null);
      setPriorityPredictionError(
        "Enter at least 5 characters in the complaint description first."
      );
      return;
    }

    if (!finalCategory) {
      setPriorityPrediction(null);
      setPriorityPredictionError(
        "Select the complaint category before predicting priority."
      );
      return;
    }

    setPriorityPredictionLoading(true);
    setPriorityPredictionError("");
    setPriorityPrediction(null);

    try {
      const response = await fetch(`${API_URL}/predict-priority`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          complaint: complaintText,
          final_category: finalCategory
        })
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item) => item.msg).join(", ")
          : data.detail;

        throw new Error(detail || "Unable to predict complaint priority.");
      }

      const predictedPriority = data.predicted_priority ?? data.priority;

      if (!predictedPriority) {
        throw new Error("The priority API did not return a priority label.");
      }

      setPriorityPrediction({
        ...data,
        predicted_priority: predictedPriority,
        sourceComplaint: complaintText,
        sourceCategory: finalCategory
      });
    } catch (error) {
      console.error("Priority Prediction Error:", error);

      setPriorityPredictionError(
        error.message === "Failed to fetch"
          ? "Cannot connect to FastAPI. Check whether the backend is running."
          : error.message
      );
    } finally {
      setPriorityPredictionLoading(false);
    }
  }

  function formatPriorityProbability(value) {
    const numericValue = Number(value);

    if (!Number.isFinite(numericValue)) {
      return null;
    }

    const percentage = numericValue <= 1 ? numericValue * 100 : numericValue;
    return `${percentage.toFixed(2)}%`;
  }

  // ---------------- SUBMIT COMPLAINT ----------------

  async function handleSubmit(event) {
    event.preventDefault();

    setLoading(true);
    setMessage("");

    const payload = {
      student_name: formData.student_name.trim(),
      roll_number: formData.roll_number.trim(),
      complaint: formData.complaint.trim(),
      location: formData.location.trim(),
      category: formData.category.trim()
    };

    try {
      const response = await fetch(`${API_URL}/complaints`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item) => item.msg).join(", ")
          : data.detail;

        throw new Error(detail || "Unable to register complaint.");
      }

      const priorityMessage = data.priority
        ? ` AI priority suggestion: ${data.priority}.`
        : " Priority is awaiting review because the ML model was unavailable.";

      setMessage(
        `Complaint registered successfully! ID: ${
          data.complaint_id ?? data.id ?? "Created"
        }.${priorityMessage}`
      );

      setFormData({ ...INITIAL_FORM_DATA });
      setPrediction(null);
      setPredictionError("");
      setPriorityPrediction(null);
      setPriorityPredictionError("");

      await fetchComplaints();
    } catch (error) {
      console.error("Submission Error:", error);

      setMessage(
        error.message === "Failed to fetch"
          ? "Cannot connect to FastAPI. Check backend and CORS."
          : `Error: ${error.message}`
      );
    } finally {
      setLoading(false);
    }
  }

  // ---------------- UPDATE COMPLAINT STATUS ----------------

  async function handleStatusChange(complaintId, newStatus) {
    setUpdatingComplaintId(complaintId);
    setStatusUpdateMessage("");
    setStatusUpdateError("");

    try {
      const response = await fetch(
        `${API_URL}/complaints/${complaintId}/status`,
        {
          method: "PATCH",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            status: newStatus
          })
        }
      );

      const data = await response.json();

      if (!response.ok) {
        const errorMessage = Array.isArray(data.detail)
          ? data.detail.map((error) => error.msg).join(", ")
          : data.detail || "Unable to update complaint status.";

        throw new Error(errorMessage);
      }

      if (data.complaint) {
        setComplaints((previousComplaints) =>
          previousComplaints.map((item) =>
            (item.complaint_id ?? item.id) === complaintId
              ? data.complaint
              : item
          )
        );
      } else {
        await fetchComplaints();
      }

      setStatusUpdateMessage(
        `Complaint #${complaintId} status updated to ${newStatus}.`
      );
    } catch (error) {
      console.error("Status Update Error:", error);

      setStatusUpdateError(
        error.message === "Failed to fetch"
          ? "Cannot connect to FastAPI. Check whether the backend is running."
          : error.message
      );
    } finally {
      setUpdatingComplaintId(null);
    }
  }

  // ---------------- FILTER COMPLAINTS ----------------

  const filteredComplaints = complaints.filter((item) => {
    const search = searchTerm.toLowerCase().trim();

    const searchableFields = [
      item.complaint_id ?? item.id,
      item.student_name,
      item.roll_number,
      item.complaint,
      item.location,
      item.category ?? item.complaint_category,
      item.priority,
      item.predicted_priority,
      item.status
    ];

    const matchesSearch = searchableFields.some((field) =>
      String(field ?? "").toLowerCase().includes(search)
    );

    const itemCategory = String(
      item.category ?? item.complaint_category ?? ""
    );

    const matchesCategory =
      categoryFilter === "All" ||
      itemCategory.toLowerCase() === categoryFilter.toLowerCase();

    const itemStatus = String(item.status ?? "");

    const matchesStatus =
      statusFilter === "All" ||
      itemStatus.toLowerCase() === statusFilter.toLowerCase();

    return matchesSearch && matchesCategory && matchesStatus;
  });

  function clearFilters() {
    setSearchTerm("");
    setCategoryFilter("All");
    setStatusFilter("All");
  }

  // ---------------- DASHBOARD UI ----------------

  return (
    <div className={darkMode ? "app dark" : "app"}>
      {/* NAVBAR */}
      <header className="navbar">
        <div className="brand">
          <div className="brand-logo">F</div>
          <div>
            <h2>FixMyCampus</h2>
            <p>Campus Complaint Management System</p>
          </div>
        </div>

        <div className="navbar-actions">
          <button
            type="button"
            className="theme-button"
            onClick={() => setDarkMode((previous) => !previous)}
          >
            {darkMode ? "☀ Light Mode" : "☾ Dark Mode"}
          </button>
          <button
            type="button"
            className={`assistant-launcher ${
              activeView === "chat" ? "active" : ""
            }`}
            onClick={() =>
              setActiveView((previous) =>
                previous === "chat" ? "dashboard" : "chat"
              )
            }
            aria-pressed={activeView === "chat"}
          >
            <span aria-hidden="true">✦</span>
            {activeView === "chat" ? "Back to dashboard" : "Ask assistant"}
          </button>
        </div>
      </header>

      {/* MAIN DASHBOARD */}
      {activeView === "chat" ? (
        <ChatAssistant
          apiUrl={API_URL}
          onBack={() => setActiveView("dashboard")}
        />
      ) : (
      <main className="dashboard">
        <div className="dashboard-heading">
          <div>
            <span className="eyebrow">CAMPUS SUPPORT PORTAL</span>
            <h1>Student Dashboard</h1>
            <p className="welcome">
              Report campus issues and track their resolution.
            </p>
          </div>
        </div>

        {/* REGISTER COMPLAINT */}
        <section className="complaint-section">
          <div className="section-heading">
            <div>
              <span className="section-kicker">NEW REQUEST</span>
              <h2>Register a Complaint</h2>
              <p>Provide the details below to report a campus issue.</p>
            </div>
            <span className="section-icon">＋</span>
          </div>

          <form onSubmit={handleSubmit} className="complaint-form">
            {/* STUDENT DETAILS */}
            <div className="form-grid two-columns">
              <div className="form-group">
                <label htmlFor="student_name">Student Name</label>
                <input
                  id="student_name"
                  type="text"
                  name="student_name"
                  value={formData.student_name}
                  onChange={handleChange}
                  placeholder="Enter your full name"
                  maxLength={100}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="roll_number">Roll Number</label>
                <input
                  id="roll_number"
                  type="text"
                  name="roll_number"
                  value={formData.roll_number}
                  onChange={handleChange}
                  placeholder="Enter your roll number"
                  maxLength={30}
                  required
                />
              </div>
            </div>

            {/* COMPLAINT DESCRIPTION */}
            <div className="form-group full-width">
              <div className="label-with-count">
                <label htmlFor="complaint">Complaint Description</label>
                <span>{formData.complaint.length}/1000</span>
              </div>

              <textarea
                id="complaint"
                name="complaint"
                value={formData.complaint}
                onChange={handleChange}
                placeholder="Describe the problem clearly. Include what happened and where you noticed it..."
                maxLength={1000}
                required
                rows={5}
              />
              <small className="field-hint">
                Please provide enough detail to help the campus team understand the issue.
              </small>
            </div>

            {/* AI CATEGORY ASSISTANCE */}
            <div className="ai-prediction-panel full-width">
              <div className="ai-panel-heading">
                <div className="ai-heading-icon">✦</div>
                <div className="ai-heading-copy">
                  <h3>AI Category Assistance</h3>
                  <p>
                    Let our machine learning model suggest the most relevant
                    complaint category.
                  </p>
                </div>
                <span className="ai-tag">ML POWERED</span>
              </div>

              <button
                type="button"
                className="predict-button"
                onClick={handlePredictCategory}
                disabled={
                  predictionLoading ||
                  formData.complaint.trim().length < 5
                }
              >
                {predictionLoading
                  ? "Analysing complaint..."
                  : "✦  Suggest Category using AI"}
              </button>

              {predictionError && (
                <div className="prediction-error" role="alert">
                  {predictionError}
                </div>
              )}

              {prediction &&
                prediction.sourceComplaint === formData.complaint.trim() && (
                  <div className="prediction-result" aria-live="polite">
                    <div className="prediction-summary">
                      <div>
                        <span className="prediction-caption">
                          AI SUGGESTION
                        </span>
                        <h4>{prediction.predicted_category}</h4>
                      </div>

                      <div className="prediction-score">
                        <strong>
                          {Number(prediction.confidence_percent).toFixed(2)}%
                        </strong>
                        <span>Top model score</span>
                      </div>
                    </div>

                    <div className="prediction-breakdown">
                      <h5>Category-wise model scores</h5>

                      {Object.entries(prediction.category_scores || {})
                        .sort((a, b) => Number(b[1]) - Number(a[1]))
                        .map(([categoryName, score]) => (
                          <div
                            className="prediction-score-row"
                            key={categoryName}
                          >
                            <div className="prediction-score-label">
                              <span>{categoryName}</span>
                              <span>{Number(score).toFixed(2)}%</span>
                            </div>

                            <div className="prediction-track">
                              <div
                                className="prediction-track-fill"
                                style={{
                                  width: `${Math.max(
                                    0,
                                    Math.min(100, Number(score))
                                  )}%`
                                }}
                              />
                            </div>
                          </div>
                        ))}
                    </div>

                    <button
                      type="button"
                      className="use-prediction-button"
                      onClick={handleUsePrediction}
                    >
                      Use Suggested Category
                    </button>

                    <p className="prediction-disclaimer">
                      This is an ML-generated suggestion, not a verified
                      decision. Review it before submitting. Model scores
                      are not guaranteed measures of real-world accuracy.
                    </p>
                  </div>
                )}
            </div>

            {/* LOCATION AND CATEGORY */}
            <div className="form-grid two-columns">
              <div className="form-group">
                <label htmlFor="location">Location</label>
                <input
                  id="location"
                  type="text"
                  name="location"
                  value={formData.location}
                  onChange={handleChange}
                  placeholder="e.g. Library, 2nd Floor"
                  maxLength={150}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="category">Complaint Category</label>
                <select
                  id="category"
                  name="category"
                  value={formData.category}
                  onChange={handleChange}
                  required
                >
                  <option value="" disabled>
                    Select a category
                  </option>

                  {CATEGORY_OPTIONS.map((category) => (
                    <option key={category} value={category}>
                      {category}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* AI PRIORITY ASSISTANCE */}
            <div className="ai-prediction-panel full-width">
              <div className="ai-panel-heading">
                <div className="ai-heading-icon">✦</div>
                <div className="ai-heading-copy">
                  <h3>AI Priority Assistance</h3>
                  <p>
                    Let the ML model recommend a priority using the complaint
                    description and your selected category.
                  </p>
                </div>
                <span className="ai-tag">ML POWERED</span>
              </div>

              <button
                type="button"
                className="predict-button"
                onClick={handlePredictPriority}
                disabled={
                  priorityPredictionLoading ||
                  formData.complaint.trim().length < 5 ||
                  !formData.category
                }
              >
                {priorityPredictionLoading
                  ? "Analysing priority..."
                  : "✦  Suggest Priority using AI"}
              </button>

              {!formData.category && (
                <p className="field-hint">
                  Select a complaint category first. The priority model uses
                  the category you submit, not the optional AI category suggestion.
                </p>
              )}

              {priorityPredictionError && (
                <div className="prediction-error" role="alert">
                  {priorityPredictionError}
                </div>
              )}

              {priorityPrediction &&
                priorityPrediction.sourceComplaint === formData.complaint.trim() &&
                priorityPrediction.sourceCategory === formData.category && (
                  <div className="prediction-result" aria-live="polite">
                    <div className="prediction-summary">
                      <div>
                        <span className="prediction-caption">
                          AI PRIORITY SUGGESTION
                        </span>
                        <h4>{priorityPrediction.predicted_priority}</h4>
                        <p className="field-hint">
                          Based on submitted category: {formData.category}
                        </p>
                      </div>

                      <div className="prediction-score">
                        {priorityPrediction.probabilities &&
                          formatPriorityProbability(
                            priorityPrediction.probabilities[
                              priorityPrediction.predicted_priority
                            ]
                          ) && (
                            <strong>
                              {formatPriorityProbability(
                                priorityPrediction.probabilities[
                                  priorityPrediction.predicted_priority
                                ]
                              )}
                            </strong>
                          )}
                        <span>Model score</span>
                      </div>
                    </div>

                    <p className="prediction-disclaimer">
                      This is an ML-generated recommendation, not an admin-confirmed
                      priority. The prediction will be saved with the complaint
                      and can be reviewed or changed by an admin in a future role-based
                      dashboard. Model scores are not guaranteed measures of
                      real-world accuracy.
                    </p>
                  </div>
                )}
            </div>

            {/* SUBMIT */}
            <div className="form-actions full-width">
              <button
                type="submit"
                className="submit-button"
                disabled={loading}
              >
                {loading ? "Submitting Complaint..." : "Submit Complaint"}
                {!loading && <span>→</span>}
              </button>
              <p>Your complaint will be added to the campus issue tracker.</p>
            </div>
          </form>

          {message && (
            <div
              className={
                message.startsWith("Error:")
                  ? "form-feedback error"
                  : "form-feedback success"
              }
              role="status"
            >
              {message}
            </div>
          )}
        </section>

        {/* COMPLAINT MANAGEMENT */}
        <section className="complaint-section">
          <div className="section-heading">
            <div>
              <span className="section-kicker">ISSUE TRACKER</span>
              <h2>All Registered Complaints</h2>
              <p>Search, filter, and monitor reported campus issues.</p>
            </div>
            <span className="total-pill">
              {complaints.length} Total
            </span>
          </div>

          {/* SEARCH AND FILTERS */}
          <div className="management-controls">
            <div className="control-group search-control">
              <label htmlFor="search">Search Complaints</label>
              <input
                id="search"
                type="text"
                className="search-input"
                placeholder="Search by ID, student, complaint, location..."
                value={searchTerm}
                onChange={(event) => setSearchTerm(event.target.value)}
              />
            </div>

            <div className="control-group">
              <label htmlFor="categoryFilter">Category</label>
              <select
                id="categoryFilter"
                className="filter-select"
                value={categoryFilter}
                onChange={(event) => setCategoryFilter(event.target.value)}
              >
                <option value="All">All Categories</option>

                {CATEGORY_OPTIONS.map((category) => (
                  <option key={category} value={category}>
                    {category}
                  </option>
                ))}

                {LEGACY_CATEGORY_OPTIONS.map((category) => (
                  <option key={category} value={category}>
                    {category} (legacy)
                  </option>
                ))}
              </select>
            </div>

            <div className="control-group">
              <label htmlFor="statusFilter">Status</label>
              <select
                id="statusFilter"
                className="filter-select"
                value={statusFilter}
                onChange={(event) => setStatusFilter(event.target.value)}
              >
                <option value="All">All Status</option>

                {STATUS_OPTIONS.map((status) => (
                  <option key={status} value={status}>
                    {status}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* FILTER SUMMARY */}
          <div className="filter-summary">
            <p className="results-count">
              Showing <strong>{filteredComplaints.length}</strong> of{" "}
              <strong>{complaints.length}</strong> complaints
            </p>

            <button
              type="button"
              className="clear-button"
              onClick={clearFilters}
            >
              Clear Filters
            </button>
          </div>

          {statusUpdateMessage && (
            <div className="status-update-success" role="status">
              {statusUpdateMessage}
            </div>
          )}

          {statusUpdateError && (
            <div className="status-update-error" role="alert">
              {statusUpdateError}
            </div>
          )}

          {fetchLoading && (
            <p className="loading-message">Loading complaints...</p>
          )}

          {fetchError && (
            <div className="error-message">
              <span>Error: {fetchError}</span>
              <button
                type="button"
                className="refresh-button"
                onClick={fetchComplaints}
              >
                Try Again
              </button>
            </div>
          )}

          {!fetchLoading && !fetchError && complaints.length === 0 && (
            <p className="empty-message">
              No complaints registered yet.
            </p>
          )}

          {!fetchLoading &&
            !fetchError &&
            complaints.length > 0 &&
            filteredComplaints.length === 0 && (
              <p className="empty-message">
                No complaints match your search or filters.
              </p>
            )}

          {/* COMPLAINT TABLE */}
          {!fetchLoading &&
            !fetchError &&
            filteredComplaints.length > 0 && (
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Student</th>
                      <th>Roll Number</th>
                      <th>Complaint</th>
                      <th>Location</th>
                      <th>Category</th>
                      <th>Priority</th>
                      <th>Status</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredComplaints.map((item, index) => {
                      const complaintId = item.complaint_id ?? item.id;
                      const currentStatus = item.status ?? "Pending";
                      const currentPriority =
                        item.priority ?? item.predicted_priority ?? "Pending Review";
                      const isUpdating =
                        updatingComplaintId === complaintId;

                      return (
                        <tr key={complaintId ?? index}>
                          <td className="id-cell">{complaintId ?? "N/A"}</td>
                          <td>{item.student_name}</td>
                          <td>{item.roll_number}</td>
                          <td className="complaint-text">
                            {item.complaint}
                          </td>
                          <td>{item.location}</td>
                          <td>
                            {item.category ??
                              item.complaint_category ??
                              "N/A"}
                          </td>
                          <td>
                            <div className="status-cell">
                              <span
                                className={`status-badge ${String(currentPriority)
                                  .toLowerCase()
                                  .replace(/\s+/g, "-")}`}
                              >
                                {currentPriority}
                              </span>
                              <small>
                                {item.priority_source === "ML"
                                  ? "AI suggestion"
                                  : item.priority_source === "Admin"
                                    ? "Admin reviewed"
                                    : "Awaiting review"}
                              </small>
                            </div>
                          </td>
                          <td>
                            <div className="status-cell">
                              <span
                                className={`status-badge ${String(
                                  currentStatus
                                )
                                  .toLowerCase()
                                  .replace(/\s+/g, "-")}`}
                              >
                                {currentStatus}
                              </span>

                              <select
                                className="status-select"
                                aria-label={`Update status for complaint ${complaintId}`}
                                value={currentStatus}
                                disabled={
                                  isUpdating ||
                                  updatingComplaintId !== null
                                }
                                onChange={(event) =>
                                  handleStatusChange(
                                    complaintId,
                                    event.target.value
                                  )
                                }
                              >
                                {STATUS_OPTIONS.map((status) => (
                                  <option key={status} value={status}>
                                    {status}
                                  </option>
                                ))}
                              </select>

                              {isUpdating && (
                                <span className="updating-text">
                                  Updating...
                                </span>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

          <div className="table-footer">
            <p className="total-count">
              Total complaints: <strong>{complaints.length}</strong>
            </p>

            <button
              type="button"
              className="refresh-button"
              onClick={fetchComplaints}
              disabled={fetchLoading || updatingComplaintId !== null}
            >
              {fetchLoading ? "Refreshing..." : "↻ Refresh Complaints"}
            </button>
          </div>
        </section>
      </main>
      )}
    </div>
  );
}

export default App;