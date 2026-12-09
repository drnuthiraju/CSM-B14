
const $ = (selector) => document.querySelector(selector);

function createElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) {
        element.className = className;
    }

    if (text !== undefined) {
        element.textContent = String(text);
    }

    return element;
}


function renderClaims(claims) {

    const container = $("#claims");

    // Remove previous results safely.
    container.replaceChildren();

    for (const claim of claims) {

        const article = createElement(
            "article",
            `claim ${claim.verdict}`
        );

        const heading = createElement(
            "h3",
            "",
            claim.verdict
        );

        const claimText = createElement(
            "p",
            "",
            claim.text
        );

        const explanation = createElement(
            "p",
            "",
            claim.explanation
        );

        const details = document.createElement("details");

        const summary = createElement(
            "summary",
            "",
            `Evidence (${claim.evidence.length})`
        );

        details.appendChild(summary);

        for (const evidence of claim.evidence) {

            const evidenceText = createElement(
                "p",
                "",
                evidence.text
            );

            details.appendChild(evidenceText);

            if (evidence.source_id) {
                details.appendChild(
                    createElement(
                        "small",
                        "",
                        `Source: ${evidence.source_id}`
                    )
                );
            }
        }

        article.append(
            heading,
            claimText,
            explanation,
            details
        );

        container.appendChild(article);
    }
}


$("#analyze").addEventListener("click", async () => {

    const prompt = $("#prompt").value.trim();

    $("#error").textContent = "";

    if (!prompt) {
        $("#error").textContent =
            "Enter a question first.";
        return;
    }

    const button = $("#analyze");

    button.disabled = true;
    button.textContent = "Analyzing…";

    try {

        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ prompt })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Request failed"
            );
        }

        if (
            !Array.isArray(data.claims) ||
            !data.claims.every(
                claim =>
                    typeof claim.text === "string" &&
                    typeof claim.verdict === "string" &&
                    typeof claim.explanation === "string" &&
                    Array.isArray(claim.evidence)
            )
        ) {
            throw new Error("Invalid verification response.");
        }

        $("#result").hidden = false;

        $("#answer").textContent = data.answer;

        $("#hallucination").textContent =
            (data.hallucination_score * 100).toFixed(1) + "%";

        $("#confidence").textContent =
            (data.confidence_score * 100).toFixed(1) + "%";

        $("#classification").textContent =
            data.classification;

        renderClaims(data.claims);

    } catch (error) {

        $("#error").textContent = error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Analyze response";
    }
});
