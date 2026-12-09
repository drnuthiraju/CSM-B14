
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const appCode = fs.readFileSync(
    path.join(__dirname, "../frontend/app.js"),
    "utf8"
);

function setup() {
    const dom = new JSDOM(`
        <button id="analyze">Analyze response</button>
        <div id="claims"></div>
    `, {
        runScripts: "outside-only"
    });

    dom.window.eval(appCode);
    return dom;
}

const payload = '<img src=x onerror="alert(1)">';

function makeClaim(text, evidence) {
    return {
        verdict: "supported",
        text: text,
        explanation: "Test explanation",
        evidence: [
            {
                text: evidence,
                source_id: "test-source"
            }
        ]
    };
}

test("Generated claims are rendered as plain text", () => {
    const dom = setup();

    dom.window.renderClaims([
        makeClaim(payload, "Normal evidence")
    ]);

    const container =
        dom.window.document.querySelector("#claims");

    assert.ok(container.textContent.includes(payload));
    assert.equal(container.querySelector("img"), null);

    dom.window.close();
});

test("Evidence is rendered as plain text", () => {
    const dom = setup();

    dom.window.renderClaims([
        makeClaim("Normal claim", payload)
    ]);

    const container =
        dom.window.document.querySelector("#claims");

    assert.ok(container.textContent.includes(payload));
    assert.equal(container.querySelector("img"), null);

    dom.window.close();
});

test("Script tags are not created", () => {
    const dom = setup();
    const script = "<script>alert(1)</script>";

    dom.window.renderClaims([
        makeClaim(script, script)
    ]);

    const container =
        dom.window.document.querySelector("#claims");

    assert.ok(container.textContent.includes(script));
    assert.equal(container.querySelector("script"), null);

    dom.window.close();
});

test("Previous claims are cleared safely", () => {
    const dom = setup();

    dom.window.renderClaims([
        makeClaim("Old claim", "Old evidence")
    ]);

    dom.window.renderClaims([
        makeClaim("New claim", "New evidence")
    ]);

    const container =
        dom.window.document.querySelector("#claims");

    assert.equal(
        container.querySelectorAll("article").length,
        1
    );

    assert.ok(container.textContent.includes("New claim"));
    assert.ok(!container.textContent.includes("Old claim"));

    dom.window.close();
});
