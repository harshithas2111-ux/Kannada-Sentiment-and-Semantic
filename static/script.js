const textInput =
    document.getElementById("textInput");

const analyzeBtn =
    document.getElementById("analyzeBtn");

const charCount =
    document.getElementById("charCount");

const messages =
    document.getElementById("messages");

const welcome =
    document.getElementById("welcome");

const loading =
    document.getElementById("loading");

const errorMessage =
    document.getElementById("errorMessage");

const historyList =
    document.getElementById("historyList");

const newAnalysisBtn =
    document.getElementById("newAnalysisBtn");

const clearHistoryBtn =
    document.getElementById("clearHistoryBtn");


/* =========================================
   HISTORY
========================================= */

let history =
    JSON.parse(
        localStorage.getItem("kannadaAIHistory") || "[]"
    );


renderHistory();


/* =========================================
   CHARACTER COUNTER
========================================= */

textInput.addEventListener("input", () => {

    charCount.textContent =
        `${textInput.value.length} / 1000`;

});


/* =========================================
   SEND BUTTON
========================================= */

analyzeBtn.addEventListener(
    "click",
    analyzeText
);


/* =========================================
   ENTER KEY
========================================= */

textInput.addEventListener(
    "keydown",
    (event) => {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {

            event.preventDefault();

            analyzeText();

        }

    }
);


/* =========================================
   EXAMPLE BUTTONS
========================================= */

document
    .querySelectorAll(".example-btn")
    .forEach(button => {

        button.addEventListener(
            "click",
            () => {

                textInput.value =
                    button.dataset.text;

                updateCounter();

                analyzeText();

            }
        );

    });


/* =========================================
   NEW ANALYSIS
========================================= */

newAnalysisBtn.addEventListener(
    "click",
    () => {

        messages.innerHTML = "";

        welcome.classList.remove("hidden");

        textInput.value = "";

        updateCounter();

        textInput.focus();

    }
);


/* =========================================
   CLEAR HISTORY
========================================= */

clearHistoryBtn.addEventListener(
    "click",
    () => {

        history = [];

        localStorage.removeItem(
            "kannadaAIHistory"
        );

        renderHistory();

    }
);


/* =========================================
   ANALYZE
========================================= */

async function analyzeText() {

    const text =
        textInput.value.trim();


    if (!text) {

        showError(
            "ದಯವಿಟ್ಟು ಕನ್ನಡ ಪಠ್ಯವನ್ನು ನಮೂದಿಸಿ."
        );

        return;

    }


    hideError();


    welcome.classList.add("hidden");


    addUserMessage(text);


    loading.classList.remove("hidden");

    analyzeBtn.disabled = true;


    try {

        const response =
            await fetch("/analyze", {

                method: "POST",

                headers: {
                    "Content-Type":
                        "application/json"
                },

                body: JSON.stringify({
                    text: text
                })

            });


        const data =
            await response.json();


        if (
            !response.ok ||
            data.status !== "success"
        ) {

            throw new Error(
                data.message ||
                "Analysis failed."
            );

        }


        addAIResult(data);


        saveHistory(
            text,
            data
        );


        textInput.value = "";

        updateCounter();


    } catch (error) {

        showError(
            "ವಿಶ್ಲೇಷಣೆ ವಿಫಲವಾಗಿದೆ: " +
            error.message
        );

    } finally {

        loading.classList.add("hidden");

        analyzeBtn.disabled = false;

        textInput.focus();

    }

}


/* =========================================
   USER MESSAGE
========================================= */

function addUserMessage(text) {

    const wrapper =
        document.createElement("div");

    wrapper.className =
        "user-message";


    const bubble =
        document.createElement("div");

    bubble.className =
        "user-bubble";

    bubble.textContent =
        text;


    wrapper.appendChild(bubble);

    messages.appendChild(wrapper);


    scrollToBottom();

}


/* =========================================
   AI RESULT
========================================= */

function addAIResult(data) {

    const wrapper =
        document.createElement("div");

    wrapper.className =
        "ai-message";


    const avatar =
        document.createElement("div");

    avatar.className =
        "ai-avatar";

    avatar.textContent =
        "ಕ";


    const content =
        document.createElement("div");

    content.className =
        "ai-content";


    const label =
        document.createElement("div");

    label.className =
        "ai-label";

    label.textContent =
        "Kannada AI";


    const card =
        document.createElement("div");

    card.className =
        "analysis-card";


    /* =====================================
       SENTIMENT
    ====================================== */

    const sentiment =
        data.sentiment ||
        "uncertain";


    const confidence =
        Number(
            data.ml_confidence || 0
        ) * 100;


    let icon = "?";


    if (
        sentiment.toLowerCase() ===
        "positive"
    ) {

        icon = "✓";

    } else if (
        sentiment.toLowerCase() ===
        "negative"
    ) {

        icon = "×";

    }


    const sentimentSection =
        document.createElement("div");

    sentimentSection.className =
        "analysis-section";


    sentimentSection.innerHTML = `

        <div class="sentiment-row">

            <div>

                <div class="small-label">
                    OVERALL SENTIMENT
                </div>

                <div class="sentiment-value">
                    ${escapeHTML(
                        sentiment.toUpperCase()
                    )}
                </div>

            </div>

            <div class="sentiment-mark">
                ${icon}
            </div>

        </div>


        <div class="confidence">

            <div class="confidence-top">

                <span>
                    ML Confidence
                </span>

                <strong>
                    ${confidence.toFixed(2)}%
                </strong>

            </div>


            <div class="progress">

                <div
                    class="progress-fill"
                    style="width:${confidence}%">
                </div>

            </div>

        </div>


        <div class="reason">

            <strong>
                Analysis Reason
            </strong>

            <br>

            ${escapeHTML(
                data.reason ||
                "No reason available."
            )}

        </div>

    `;


    card.appendChild(
        sentimentSection
    );


    /* =====================================
       ASPECT ANALYSIS
    ====================================== */

    const aspectSection =
        document.createElement("div");

    aspectSection.className =
        "analysis-section";


    const aspects =
        data.aspects || {};


    let aspectList =
        Array.isArray(aspects)
            ? aspects
            : Object.values(aspects);


    let aspectHTML = "";


    if (aspectList.length === 0) {

        aspectHTML = `

            <div class="no-aspects">

                No specific aspect detected
                in this review.

            </div>

        `;

    } else {

        aspectList.forEach(
            aspect => {

                aspectHTML += `

                    <div class="aspect-card">

                        <div class="aspect-card-top">

                            <span class="aspect-name">

                                ${escapeHTML(
                                    aspect.aspect ||
                                    "Unknown"
                                )}

                                ${
                                    aspect.kannada_term
                                    ? " · " +
                                      escapeHTML(
                                          aspect.kannada_term
                                      )
                                    : ""
                                }

                            </span>


                            <span class="aspect-sentiment">

                                ${escapeHTML(
                                    aspect.sentiment ||
                                    "Uncertain"
                                )}

                            </span>

                        </div>


                        <div class="aspect-info">

                            <span>

                                Confidence:
                                ${
                                    (
                                        Number(
                                            aspect.confidence ||
                                            0
                                        ) * 100
                                    ).toFixed(0)
                                }%

                            </span>


                            <span>

                                ${
                                    escapeHTML(
                                        aspect.method ||
                                        "Analysis"
                                    )
                                }

                            </span>

                        </div>


                        <div class="aspect-context">

                            ${
                                escapeHTML(
                                    aspect.context ||
                                    ""
                                )
                            }

                        </div>

                    </div>

                `;

            }
        );

    }


    aspectSection.innerHTML = `

        <div class="aspect-header">

            <div>

                <div class="small-label">
                    SEMANTIC ANALYSIS
                </div>

                <strong>
                    Detected Aspects
                </strong>

            </div>


            <span class="aspect-overall">

                ${
                    escapeHTML(
                        data.aspect_overall_sentiment ||
                        "Uncertain"
                    )
                }

            </span>

        </div>


        ${aspectHTML}

    `;


    card.appendChild(
        aspectSection
    );


    /* =====================================
       MODEL ANALYSIS
    ====================================== */

    const modelSection =
        document.createElement("div");

    modelSection.className =
        "analysis-section";


    const ruleConfidence =
        Number(
            data.rule_confidence || 0
        ) * 100;


    modelSection.innerHTML = `

        <div class="small-label">
            MODEL ANALYSIS
        </div>


        <div class="model-grid">


            <div class="model-card">

                <span>
                    Rule-Based Model
                </span>

                <strong>
                    ${escapeHTML(
                        data.rule_based ||
                        "—"
                    )}
                </strong>

                <small>
                    Confidence:
                    ${ruleConfidence.toFixed(2)}%
                </small>

            </div>


            <div class="model-card">

                <span>
                    Machine Learning
                </span>

                <strong>
                    ${escapeHTML(
                        data.ml_prediction ||
                        "—"
                    )}
                </strong>

                <small>
                    Confidence:
                    ${confidence.toFixed(2)}%
                </small>

            </div>


        </div>

    `;


    card.appendChild(
        modelSection
    );


    content.appendChild(label);

    content.appendChild(card);

    wrapper.appendChild(avatar);

    wrapper.appendChild(content);

    messages.appendChild(wrapper);


    scrollToBottom();

}


/* =========================================
   SAVE HISTORY
========================================= */

function saveHistory(text, data) {

    const item = {

        text: text,

        sentiment:
            data.sentiment,

        confidence:
            data.ml_confidence,

        timestamp:
            new Date().toLocaleString()

    };


    history.unshift(item);


    if (history.length > 30) {

        history =
            history.slice(0, 30);

    }


    localStorage.setItem(
        "kannadaAIHistory",
        JSON.stringify(history)
    );


    renderHistory();

}


/* =========================================
   RENDER HISTORY
========================================= */

function renderHistory() {

    historyList.innerHTML = "";


    if (history.length === 0) {

        historyList.innerHTML = `

            <div class="empty-history">

                No previous analyses

            </div>

        `;

        return;

    }


    history.forEach(
        (item, index) => {

            const button =
                document.createElement("button");

            button.className =
                "history-item";

            button.textContent =
                item.text;


            button.title =
                item.text;


            button.addEventListener(
                "click",
                () => {

                    textInput.value =
                        item.text;

                    updateCounter();

                    textInput.focus();

                }
            );


            historyList.appendChild(button);

        }
    );

}


/* =========================================
   COUNTER
========================================= */

function updateCounter() {

    charCount.textContent =
        `${textInput.value.length} / 1000`;

}


/* =========================================
   SCROLL
========================================= */

function scrollToBottom() {

    setTimeout(
        () => {

            const chatArea =
                document.getElementById(
                    "chatArea"
                );

            chatArea.scrollTo({

                top: chatArea.scrollHeight,

                behavior: "smooth"

            });

        },
        100
    );

}


/* =========================================
   ERROR
========================================= */

function showError(message) {

    errorMessage.textContent =
        message;

    errorMessage.classList.remove(
        "hidden"
    );

}


function hideError() {

    errorMessage.classList.add(
        "hidden"
    );

}


/* =========================================
   HTML SAFETY
========================================= */

function escapeHTML(value) {

    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");

}