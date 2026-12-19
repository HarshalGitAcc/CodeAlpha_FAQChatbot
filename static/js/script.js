(function () {
  "use strict";

  const MAX_LENGTH = 1000;

  const chatPanel = document.getElementById("chat-panel");
  const chatMessages = document.getElementById("chat-messages");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const clearChatBtn = document.getElementById("clear-chat-btn");
  const validationMsg = document.getElementById("validation-msg");
  const charCount = document.getElementById("char-count");
  const topicsSidebar = document.getElementById("topics-sidebar");
  const toggleTopicsBtn = document.getElementById("toggle-topics-btn");
  const closeTopicsBtn = document.getElementById("close-topics-btn");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");

  const logoUrl =
    (chatPanel && chatPanel.getAttribute("data-logo-url")) ||
    "/static/images/querybridge-logo.svg";

  let isPending = false;
  let sessionGeneration = 0;
  let activeAbortController = null;

  function formatTimestamp(date) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function showConversation() {
    if (chatPanel) {
      chatPanel.classList.add("has-messages");
    }
  }

  function showWelcome() {
    if (chatPanel) {
      chatPanel.classList.remove("has-messages");
    }
    chatMessages.innerHTML = "";
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function autoResizeInput() {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 132) + "px";
  }

  function updateCharCount() {
    const len = chatInput.value.length;
    charCount.textContent = len + " / " + MAX_LENGTH;
  }

  function setValidationError(text) {
    validationMsg.textContent = text;
  }

  function clearValidationError() {
    validationMsg.textContent = "";
  }

  function setPendingState(pending) {
    isPending = pending;
    sendBtn.disabled = pending;
    chatInput.disabled = pending;
  }

  function createAssistantAvatar() {
    const img = document.createElement("img");
    img.src = logoUrl;
    img.alt = "QueryBridge";
    img.className = "assistant-avatar";
    img.width = 28;
    img.height = 28;
    return img;
  }

  function appendMessage(role, text, options) {
    showConversation();
    const opts = options || {};
    const row = document.createElement("div");
    row.className = "message-row " + role + (opts.isError ? " error" : "");

    if (role === "bot") {
      row.appendChild(createAssistantAvatar());
    }

    const content = document.createElement("div");
    content.className = "message-content";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;
    content.appendChild(bubble);

    if (opts.retryText) {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "retry-btn";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", function () {
        if (!isPending) {
          sendMessage(opts.retryText, { skipUserBubble: true });
        }
      });
      bubble.appendChild(document.createElement("br"));
      bubble.appendChild(retryBtn);
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const timeSpan = document.createElement("span");
    timeSpan.textContent = formatTimestamp(new Date());
    meta.appendChild(timeSpan);

    if (opts.category) {
      const categoryChip = document.createElement("span");
      categoryChip.className = "category-chip";
      categoryChip.textContent = opts.category;
      meta.appendChild(categoryChip);
    }

    content.appendChild(meta);
    row.appendChild(content);
    chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendTypingIndicator() {
    showConversation();
    const row = document.createElement("div");
    row.className = "message-row bot";
    row.setAttribute("aria-label", "Assistant is typing");
    row.appendChild(createAssistantAvatar());

    const content = document.createElement("div");
    content.className = "message-content";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    const dots = document.createElement("div");
    dots.className = "typing-dots";
    for (let i = 0; i < 3; i += 1) {
      dots.appendChild(document.createElement("span"));
    }

    bubble.appendChild(dots);
    content.appendChild(bubble);
    row.appendChild(content);
    chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  async function sendMessage(rawText, options) {
    const opts = options || {};
    if (isPending) {
      return;
    }

    const trimmed = rawText.trim();
    if (!trimmed) {
      setValidationError("Please enter a question before sending.");
      chatInput.focus();
      return;
    }

    if (trimmed.length > MAX_LENGTH) {
      setValidationError(
        "Your question exceeds the " + MAX_LENGTH + "-character limit."
      );
      return;
    }

    clearValidationError();

    if (!opts.skipUserBubble) {
      appendMessage("user", trimmed);
    }

    if (!opts.preserveInput) {
      chatInput.value = "";
      autoResizeInput();
      updateCharCount();
    }

    const requestGeneration = sessionGeneration;
    activeAbortController = new AbortController();
    setPendingState(true);
    const typingRow = appendTypingIndicator();

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ message: trimmed }),
        signal: activeAbortController.signal,
      });

      const data = await response.json().catch(function () {
        return null;
      });

      if (requestGeneration !== sessionGeneration) {
        return;
      }

      if (typingRow.parentNode) {
        typingRow.parentNode.removeChild(typingRow);
      }

      if (!response.ok) {
        const errorMessage =
          data && data.error
            ? data.error
            : "Unable to process your request right now.";
        appendMessage("bot", errorMessage, {
          isError: true,
          retryText: trimmed,
        });
        return;
      }

      const answer =
        data && typeof data.answer === "string"
          ? data.answer
          : "No response received from the server.";
      const category =
        data && data.matched && data.category ? data.category : null;

      appendMessage("bot", answer, { category: category });
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (requestGeneration !== sessionGeneration) {
        return;
      }
      if (typingRow.parentNode) {
        typingRow.parentNode.removeChild(typingRow);
      }
      appendMessage(
        "bot",
        "Network error: could not reach the QueryBridge server.",
        {
          isError: true,
          retryText: trimmed,
        }
      );
    } finally {
      if (requestGeneration === sessionGeneration) {
        activeAbortController = null;
        setPendingState(false);
        chatInput.focus();
      }
    }
  }

  function clearChat() {
    sessionGeneration += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    setPendingState(false);
    clearValidationError();
    chatInput.value = "";
    autoResizeInput();
    updateCharCount();
    showWelcome();
    chatInput.focus();
  }

  function openTopicsSidebar() {
    topicsSidebar.classList.add("open");
    sidebarBackdrop.hidden = false;
    toggleTopicsBtn.setAttribute("aria-expanded", "true");
  }

  function closeTopicsSidebar() {
    topicsSidebar.classList.remove("open");
    sidebarBackdrop.hidden = true;
    toggleTopicsBtn.setAttribute("aria-expanded", "false");
  }

  chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    sendMessage(chatInput.value);
  });

  chatInput.addEventListener("input", function () {
    clearValidationError();
    autoResizeInput();
    updateCharCount();
  });

  chatInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage(chatInput.value);
    }
  });

  clearChatBtn.addEventListener("click", clearChat);

  document.querySelectorAll(".suggested-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const question = btn.getAttribute("data-question") || "";
      sendMessage(question, { preserveInput: true });
    });
  });

  document.querySelectorAll(".topic-question-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const question = btn.getAttribute("data-question") || "";
      closeTopicsSidebar();
      sendMessage(question, { preserveInput: true });
    });
  });

  if (toggleTopicsBtn) {
    toggleTopicsBtn.addEventListener("click", openTopicsSidebar);
  }
  if (closeTopicsBtn) {
    closeTopicsBtn.addEventListener("click", closeTopicsSidebar);
  }
  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener("click", closeTopicsSidebar);
  }

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && topicsSidebar.classList.contains("open")) {
      closeTopicsSidebar();
    }
  });

  updateCharCount();
})();
