
const textInput = document.getElementById("textInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const charCount = document.getElementById("charCount");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const historyList = document.getElementById("historyList");
const newAnalysisBtn = document.getElementById("newAnalysisBtn");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

let currentConversationId = null;
let isSending = false;

loadChatHistory();
updateCounter();

textInput.addEventListener("input", updateCounter);
analyzeBtn.addEventListener("click", sendMessage);

textInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});

document.querySelectorAll(".example-btn").forEach(button => {
    button.addEventListener("click", () => {
        textInput.value = button.dataset.text;
        updateCounter();
        sendMessage();
    });
});

newAnalysisBtn.addEventListener("click", () => {
    currentConversationId = null;
    messages.innerHTML = "";
    welcome.classList.remove("hidden");
    textInput.value = "";

    updateCounter();
    hideError();
    updateActiveHistory();
    textInput.focus();
});

clearHistoryBtn.addEventListener("click", async () => {
    if (!confirm("ಎಲ್ಲಾ ಹಿಂದಿನ ಸಂಭಾಷಣೆಗಳನ್ನು ಅಳಿಸಲು ಬಯಸುವಿರಾ?")) {
        return;
    }

    try {
        const response = await fetch("/chats", {
            method: "DELETE"
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "ಇತಿಹಾಸ ಅಳಿಸಲಾಗಲಿಲ್ಲ.");
        }

        currentConversationId = null;
        messages.innerHTML = "";
        welcome.classList.remove("hidden");

        await loadChatHistory();
        textInput.focus();

    } catch (error) {
        showError(error.message);
    }
});

// Send message to Gemini AND sentiment analyzer
async function sendMessage() {
    const text = textInput.value.trim();

    if (!text || isSending) return;

    hideError();

    welcome.classList.add("hidden");
    addUserMessage(text);

    textInput.value = "";
    updateCounter();

    loading.classList.remove("hidden");
    analyzeBtn.disabled = true;
    isSending = true;

    try {
        // 1. Get conversational response from Gemini
        const chatResponse = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: text,
                conversation_id: currentConversationId
            })
        });

        const chatData = await chatResponse.json();

        if (!chatResponse.ok || chatData.status !== "success") {
            throw new Error(chatData.message || "ಪ್ರತಿಕ್ರಿಯೆ ಪಡೆಯಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.");
        }

        currentConversationId = chatData.conversation_id;

        addAIMessage(chatData.reply);
        console.log("Gemini response displayed");

        console.log("Starting sentiment analysis...");
        console.log("Calling /analyze now");

        // 2. Get sentiment predictions from all models
        const analyzeResponse = await fetch("/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                text: text
            })
        });

        const analyzeData = await analyzeResponse.json();
        console.log("Sentiment data received:", analyzeData);
        console.log("Calling sentiment display function...");

        if (!analyzeResponse.ok || analyzeData.status !== "success") {
            throw new Error(analyzeData.message || "Sentiment analysis failed.");
        }

        // 3. Display sentiment results
        addSentimentResult(analyzeData);
        console.log("Sentiment card display function completed");

        await loadChatHistory();
        updateActiveHistory();

    } catch (error) {
        showError("ಕ್ಷಮಿಸಿ, ಒಂದು ದೋಷ ಸಂಭವಿಸಿದೆ. " + error.message);

    } finally {
        loading.classList.add("hidden");
        analyzeBtn.disabled = false;
        isSending = false;
        textInput.focus();
    }
}

// Display user message
function addUserMessage(text) {
    const wrapper = document.createElement("div");
    wrapper.className = "user-message";

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = text;

    wrapper.appendChild(bubble);
    messages.appendChild(wrapper);

    scrollToBottom();
}

// Display AI response
function addAIMessage(text) {
    const wrapper = document.createElement("div");
    wrapper.className = "ai-message";

    const avatar = document.createElement("div");
    avatar.className = "ai-avatar";
    avatar.textContent = "ಕ";

    const content = document.createElement("div");
    content.className = "ai-content";

    const label = document.createElement("div");
    label.className = "ai-label";
    label.textContent = "ಕನ್ನಡ ಸಹಾಯಕ";

    const bubble = document.createElement("div");
    bubble.className = "analysis-card";

    if (window.marked && window.DOMPurify) {
        bubble.innerHTML = DOMPurify.sanitize(marked.parse(text));
    } else {
        bubble.textContent = text;
    }

    content.appendChild(label);
    content.appendChild(bubble);

    wrapper.appendChild(avatar);
    wrapper.appendChild(content);

    messages.appendChild(wrapper);
    scrollToBottom();
}

// Display all sentiment model results
function addSentimentResult(data) {
    const wrapper = document.createElement("div");
    wrapper.className = "ai-message";

    const content = document.createElement("div");
    content.className = "ai-content";

    const label = document.createElement("div");
    label.className = "ai-label";
    label.textContent = "ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ";

    const card = document.createElement("div");
    card.className = "analysis-card sentiment-result";

    function addResultRow(title, prediction, confidence) {
        const row = document.createElement("div");
        row.className = "sentiment-row";

        const name = document.createElement("strong");
        name.textContent = title;

        const result = document.createElement("span");
        result.textContent = prediction;

        const score = document.createElement("small");
        score.textContent =
            confidence !== undefined
                ? `${(Number(confidence) * 100).toFixed(2)}% confidence`
                : "";

        row.appendChild(name);
        row.appendChild(result);
        row.appendChild(score);

        card.appendChild(row);
    }

    const heading = document.createElement("h3");
    heading.textContent = "ಅಂತಿಮ ಭಾವನೆ: " + data.sentiment;
    card.appendChild(heading);

    addResultRow(
        "Rule-Based",
        data.rule_based,
        data.rule_confidence
    );

    addResultRow(
        "TF-IDF + Logistic Regression",
        data.ml_prediction,
        data.ml_confidence
    );

    addResultRow(
        "MuRIL",
        data.muril_prediction,
        data.muril_confidence
    );

    const reason = document.createElement("p");
    reason.textContent = "ಕಾರಣ: " + data.reason;
    card.appendChild(reason);

    const aspectHeading = document.createElement("strong");
    aspectHeading.textContent = "Aspect Analysis";
    card.appendChild(aspectHeading);

    const aspects = data.aspects || {};

    if (Object.keys(aspects).length > 0) {
        const aspectList = document.createElement("ul");

        Object.entries(aspects).forEach(([aspect, result]) => {
            const item = document.createElement("li");
            item.textContent =
                `${aspect}: ${result.sentiment || "Unknown"}`;
            aspectList.appendChild(item);
        });

        card.appendChild(aspectList);
    } else {
        const noAspect = document.createElement("p");
        noAspect.textContent =
            "ಈ ವಾಕ್ಯದಲ್ಲಿ ನಿರ್ದಿಷ್ಟ ಅಂಶಗಳನ್ನು ಗುರುತಿಸಲಾಗಿಲ್ಲ.";
        card.appendChild(noAspect);
    }

    const overall = document.createElement("p");
    overall.textContent =
        "Aspect overall sentiment: " + data.aspect_overall_sentiment;

    card.appendChild(overall);

    content.appendChild(label);
    content.appendChild(card);
    wrapper.appendChild(content);

    messages.appendChild(wrapper);
    scrollToBottom();
}

// Load conversation history
async function loadChatHistory() {
    try {
        const response = await fetch("/chats");
        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error("ಇತಿಹಾಸವನ್ನು ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.");
        }

        historyList.innerHTML = "";

        if (!data.conversations || data.conversations.length === 0) {
            historyList.textContent = "ಯಾವುದೇ ಹಿಂದಿನ ಸಂಭಾಷಣೆಗಳಿಲ್ಲ";
            return;
        }

        data.conversations.forEach(chat => {
            const row = document.createElement("div");
            row.className = "history-row";

            const titleButton = document.createElement("button");
            titleButton.className = "history-item";
            titleButton.textContent = chat.title;
            titleButton.title = chat.title;
            titleButton.dataset.chatId = chat.id;

            if (chat.id === currentConversationId) {
                titleButton.classList.add("active");
            }

            titleButton.addEventListener("click", () => {
                openConversation(chat.id);
            });

            const deleteButton = document.createElement("button");
            deleteButton.className = "delete-chat-btn";
            deleteButton.textContent = "×";
            deleteButton.title = "ಈ ಸಂಭಾಷಣೆಯನ್ನು ಅಳಿಸಿ";

            deleteButton.addEventListener("click", event => {
                event.stopPropagation();
                deleteConversation(chat.id);
            });

            row.appendChild(titleButton);
            row.appendChild(deleteButton);

            historyList.appendChild(row);
        });

    } catch (error) {
        console.error("History error:", error);
    }
}

// Open previous conversation
async function openConversation(conversationId) {
    try {
        const response = await fetch(`/chats/${conversationId}`);
        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error("ಸಂಭಾಷಣೆಯನ್ನು ತೆರೆಯಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.");
        }

        currentConversationId = conversationId;

        messages.innerHTML = "";
        welcome.classList.add("hidden");

        data.messages.forEach(message => {
            if (message.role === "user") {
                addUserMessage(message.content);
            } else if (message.role === "model") {
                addAIMessage(message.content);
            }
        });

        updateActiveHistory();
        textInput.focus();

    } catch (error) {
        showError(error.message);
    }
}

// Delete one conversation
async function deleteConversation(conversationId) {
    if (!confirm("ಈ ಸಂಭಾಷಣೆಯನ್ನು ಅಳಿಸಲು ಬಯಸುವಿರಾ?")) {
        return;
    }

    try {
        const response = await fetch(`/chats/${conversationId}`, {
            method: "DELETE"
        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "ಸಂಭಾಷಣೆಯನ್ನು ಅಳಿಸಲಾಗಲಿಲ್ಲ.");
        }

        if (currentConversationId === conversationId) {
            currentConversationId = null;
            messages.innerHTML = "";
            welcome.classList.remove("hidden");
        }

        await loadChatHistory();
        updateActiveHistory();

    } catch (error) {
        showError(error.message);
    }
}

// Highlight selected conversation
function updateActiveHistory() {
    document.querySelectorAll(".history-item").forEach(button => {
        button.classList.remove("active");
    });

    if (!currentConversationId) return;

    const button = document.querySelector(
        `.history-item[data-chat-id="${CSS.escape(String(currentConversationId))}"]`
    );

    if (button) button.classList.add("active");
}

// Character counter
function updateCounter() {
    charCount.textContent = `${textInput.value.length} / 1000`;
}

function scrollToBottom() {
    const chatArea = document.getElementById("chatArea");

    if (chatArea) {
        chatArea.scrollTop = chatArea.scrollHeight;
    }
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");
}

function hideError() {
    errorMessage.classList.add("hidden");
}
