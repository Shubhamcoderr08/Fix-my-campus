import { useEffect, useRef, useState } from "react";
import "./ChatAssistant.css";

const SESSIONS_STORAGE_KEY = "fixmycampus.chat.sessions";
const ACTIVE_SESSION_STORAGE_KEY = "fixmycampus.chat.activeSession";

function readSavedChats() {
  try {
    const storedSessions = JSON.parse(
      window.localStorage.getItem(SESSIONS_STORAGE_KEY) || "[]"
    );
    const sessions = Array.isArray(storedSessions)
      ? storedSessions.filter(
          (session) =>
            typeof session.sessionId === "string" &&
            typeof session.title === "string"
        )
      : [];
    const storedActiveId = window.localStorage.getItem(
      ACTIVE_SESSION_STORAGE_KEY
    );
    const activeSessionId = sessions.some(
      (session) => session.sessionId === storedActiveId
    )
      ? storedActiveId
      : sessions[0]?.sessionId || "";

    return { sessions, activeSessionId, error: "" };
  } catch {
    return {
      sessions: [],
      activeSessionId: "",
      error: "Saved conversations could not be read from this browser."
    };
  }
}

function getErrorMessage(data, fallback) {
  if (Array.isArray(data?.detail)) {
    return data.detail.map((item) => item.msg).join(", ");
  }

  return data?.detail || fallback;
}

function getSessionTitle(message) {
  const singleLine = message.replace(/\s+/g, " ").trim();
  return singleLine.length > 34
    ? `${singleLine.slice(0, 34)}...`
    : singleLine;
}

function ChatAssistant({ apiUrl, onBack }) {
  const [savedChats] = useState(readSavedChats);
  const [sessions, setSessions] = useState(savedChats.sessions);
  const [activeSessionId, setActiveSessionId] = useState(
    savedChats.activeSessionId
  );
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState(savedChats.error);
  const [loadingHistory, setLoadingHistory] = useState(
    Boolean(savedChats.activeSessionId)
  );
  const [creatingSession, setCreatingSession] = useState(false);
  const [sending, setSending] = useState(false);
  const messageEndRef = useRef(null);
  const skipHistoryLoadRef = useRef("");

  useEffect(() => {
    if (!activeSessionId) {
      return undefined;
    }

    if (skipHistoryLoadRef.current === activeSessionId) {
      skipHistoryLoadRef.current = "";
      return undefined;
    }

    let isCurrentRequest = true;

    async function loadMessages() {
      try {
        const response = await fetch(
          `${apiUrl}/chat/sessions/${encodeURIComponent(
            activeSessionId
          )}/messages`
        );
        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            getErrorMessage(data, "Unable to load this conversation.")
          );
        }

        if (isCurrentRequest) {
          setError("");
          setMessages(
            (data.messages || []).map((message) => ({
              id: message.message_id,
              role: message.role,
              content: message.content
            }))
          );
        }
      } catch (loadError) {
        if (isCurrentRequest) {
          setError(
            loadError.message === "Failed to fetch"
              ? "Cannot connect to the chat service. Check whether the backend is running."
              : loadError.message
          );
          setMessages([]);
        }
      } finally {
        if (isCurrentRequest) {
          setLoadingHistory(false);
        }
      }
    }

    loadMessages();

    return () => {
      isCurrentRequest = false;
    };
  }, [activeSessionId, apiUrl]);

  useEffect(() => {
    messageEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  function persistSessions(nextSessions) {
    setSessions(nextSessions);

    try {
      window.localStorage.setItem(
        SESSIONS_STORAGE_KEY,
        JSON.stringify(nextSessions)
      );
    } catch {
      setError("This conversation could not be saved in browser storage.");
    }
  }

  function persistActiveSession(sessionId) {
    setActiveSessionId(sessionId);

    try {
      window.localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, sessionId);
    } catch {
      setError("The active conversation could not be saved in browser storage.");
    }
  }

  function rememberSession(sessionId, firstMessage = "") {
    const existing = sessions.find(
      (session) => session.sessionId === sessionId
    );
    const nextSession = {
      sessionId,
      title:
        existing?.title && existing.title !== "New conversation"
          ? existing.title
          : firstMessage
            ? getSessionTitle(firstMessage)
            : existing?.title || "New conversation",
      updatedAt: new Date().toISOString()
    };
    const nextSessions = [
      nextSession,
      ...sessions.filter((session) => session.sessionId !== sessionId)
    ];

    persistSessions(nextSessions);
  }

  async function createSession() {
    const response = await fetch(`${apiUrl}/chat/sessions`, {
      method: "POST"
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        getErrorMessage(data, "Unable to start a new conversation.")
      );
    }

    if (!data.session_id) {
      throw new Error("The chat service did not return a session ID.");
    }

    return data.session_id;
  }

  async function handleNewConversation() {
    setCreatingSession(true);
    setLoadingHistory(false);
    setError("");

    try {
      const sessionId = await createSession();
      rememberSession(sessionId);
      skipHistoryLoadRef.current = sessionId;
      persistActiveSession(sessionId);
      setMessages([]);
      setDraft("");
    } catch (createError) {
      setError(
        createError.message === "Failed to fetch"
          ? "Cannot connect to the chat service. Check whether the backend is running."
          : createError.message
      );
    } finally {
      setCreatingSession(false);
    }
  }

  async function handleSendMessage(event) {
    event.preventDefault();

    const message = draft.trim();

    if (!message || sending || loadingHistory) {
      return;
    }

    setSending(true);
    setError("");

    const optimisticId = `pending-${Date.now()}`;
    setMessages((currentMessages) => [
      ...currentMessages,
      { id: optimisticId, role: "user", content: message }
    ]);

    try {
      let sessionId = activeSessionId;

      if (!sessionId) {
        sessionId = await createSession();
        rememberSession(sessionId, message);
        skipHistoryLoadRef.current = sessionId;
        persistActiveSession(sessionId);
      } else {
        rememberSession(sessionId, message);
      }

      const response = await fetch(`${apiUrl}/chat/message`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          session_id: sessionId,
          message
        })
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          getErrorMessage(data, "Unable to send your message.")
        );
      }

      if (!data.assistant_response) {
        throw new Error("The chat service returned an empty response.");
      }

      setMessages((currentMessages) => [
        ...currentMessages.filter((item) => item.id !== optimisticId),
        { id: `${Date.now()}-user`, role: "user", content: message },
        {
          id: `${Date.now()}-assistant`,
          role: "assistant",
          content: data.assistant_response
        }
      ]);
      setDraft("");
      rememberSession(sessionId, message);
    } catch (sendError) {
      setMessages((currentMessages) =>
        currentMessages.filter((item) => item.id !== optimisticId)
      );
      setError(
        sendError.message === "Failed to fetch"
          ? "Cannot connect to the chat service. Check whether the backend is running."
          : sendError.message
      );
    } finally {
      setSending(false);
    }
  }

  function handleSelectSession(sessionId) {
    if (sessionId === activeSessionId || sending || loadingHistory) {
      return;
    }

    setLoadingHistory(true);
    setError("");
    persistActiveSession(sessionId);
  }

  const activeSession = sessions.find(
    (session) => session.sessionId === activeSessionId
  );

  return (
    <main className="assistant-page">
      <section className="assistant-panel" aria-label="Campus assistant">
        <aside className="assistant-sidebar">
          <div className="assistant-sidebar-heading">
            <div className="assistant-brand-icon" aria-hidden="true">
              ✦
            </div>
            <div>
              <h1>Campus assistant</h1>
              <p>Ask about FixMyCampus</p>
            </div>
          </div>

          <button
            type="button"
            className="new-chat-button"
            onClick={handleNewConversation}
            disabled={creatingSession || sending}
          >
            <span aria-hidden="true">＋</span>
            {creatingSession ? "Starting chat..." : "New conversation"}
          </button>

          <div className="assistant-history">
            <p className="assistant-history-label">RECENT CONVERSATIONS</p>
            {sessions.length === 0 ? (
              <p className="assistant-no-history">
                Your conversations will appear here.
              </p>
            ) : (
              <div className="assistant-session-list">
                {sessions.map((session) => (
                  <button
                    type="button"
                    key={session.sessionId}
                    className={`assistant-session ${
                      session.sessionId === activeSessionId ? "selected" : ""
                    }`}
                    onClick={() => handleSelectSession(session.sessionId)}
                    disabled={sending || loadingHistory}
                    title={session.title}
                  >
                    <span aria-hidden="true">◷</span>
                    <span>{session.title}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="assistant-sidebar-footer">
            <span className="assistant-online-indicator" />
            Answers grounded in campus knowledge
          </div>
        </aside>

        <div className="assistant-chat">
          <header className="assistant-chat-header">
            <div>
              <span className="assistant-chat-eyebrow">FIXMYCAMPUS SUPPORT</span>
              <h2>{activeSession?.title || "Ask the campus assistant"}</h2>
            </div>
            <button
              type="button"
              className="assistant-back-button"
              onClick={onBack}
            >
              <span aria-hidden="true">←</span> Dashboard
            </button>
          </header>

          {error && (
            <div className="assistant-error" role="alert">
              <span>{error}</span>
              <button type="button" onClick={() => setError("")}>
                Dismiss
              </button>
            </div>
          )}

          <div
            className="assistant-messages"
            aria-live="polite"
            aria-busy={loadingHistory || sending}
          >
            {loadingHistory ? (
              <div className="assistant-loading-history">
                <span className="assistant-spinner" />
                Loading conversation...
              </div>
            ) : messages.length === 0 ? (
              <div className="assistant-welcome">
                <div className="assistant-welcome-icon" aria-hidden="true">
                  ✦
                </div>
                <span className="assistant-chat-eyebrow">
                  YOUR CAMPUS, MADE EASIER
                </span>
                <h3>Hi! How can I help?</h3>
                <p>
                  Ask me about complaint categories, statuses, or how to use
                  FixMyCampus. I’ll stick to verified campus information.
                </p>
                <div className="assistant-suggestions">
                  {[
                    "Which category is right for a broken classroom fan?",
                    "What complaint statuses are available?"
                  ].map((suggestion) => (
                    <button
                      type="button"
                      key={suggestion}
                      onClick={() => setDraft(suggestion)}
                    >
                      {suggestion}
                      <span aria-hidden="true">↗</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="assistant-message-list">
                {messages.map((message) => (
                  <article
                    className={`assistant-message ${
                      message.role === "user" ? "student" : "bot"
                    }`}
                    key={message.id}
                  >
                    {message.role !== "user" && (
                      <div className="assistant-avatar" aria-hidden="true">
                        ✦
                      </div>
                    )}
                    <div className="assistant-message-content">
                      <span className="assistant-message-author">
                        {message.role === "user" ? "You" : "Campus assistant"}
                      </span>
                      <p>{message.content}</p>
                    </div>
                  </article>
                ))}
                {sending && (
                  <div className="assistant-typing" role="status">
                    <span className="assistant-avatar" aria-hidden="true">
                      ✦
                    </span>
                    <span className="assistant-typing-dots">
                      <i />
                      <i />
                      <i />
                    </span>
                    <span className="visually-hidden">
                      Assistant is responding
                    </span>
                  </div>
                )}
                <div ref={messageEndRef} />
              </div>
            )}
          </div>

          <form className="assistant-composer" onSubmit={handleSendMessage}>
            <label className="visually-hidden" htmlFor="assistant-message">
              Message the campus assistant
            </label>
            <textarea
              id="assistant-message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="Ask a question about campus complaints..."
              maxLength={2000}
              rows={1}
              disabled={loadingHistory || sending}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <button
              type="submit"
              className="assistant-send-button"
              disabled={!draft.trim() || loadingHistory || sending}
              aria-label="Send message"
            >
              {sending ? "..." : "↑"}
            </button>
            <p>AI responses can make mistakes. Please verify important details.</p>
          </form>
        </div>
      </section>
    </main>
  );
}

export default ChatAssistant;
