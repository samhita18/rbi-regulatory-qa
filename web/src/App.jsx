import { useEffect, useState } from "react";
import Answer from "./Answer.jsx";
import Results from "./Results.jsx";

const EXAMPLES = [
  "After how many days overdue must an urban co-operative bank treat a non-agricultural gold loan as an NPA?",
  "Does a bank need RBI authorisation to act as a payment aggregator?",
  "How often must a commercial bank review its country exposure limits?",
  "What are the income tax slabs under the new regime?",
];

async function ask(question) {
  const reply = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const body = await reply.json().catch(() => ({}));
  if (reply.ok) return body;
  // FastAPI sends a text for our own errors and a list for invalid input
  throw new Error(typeof body.detail === "string" ? body.detail : "Please ask a question of 5 to 500 characters.");
}

export default function App() {
  const [tab, setTab] = useState("ask");
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState([]);
  const [waiting, setWaiting] = useState(0);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(() => setWaiting((s) => (s ? s + 1 : 0)), 1000);
    return () => clearInterval(timer);
  }, [waiting > 0]);

  async function submit(text) {
    const q = text.trim();
    if (q.length < 5 || waiting) return;
    setQuestion(q);
    setError("");
    setWaiting(1);
    try {
      const result = await ask(q);
      setHistory((old) => [{ id: Date.now(), ...result }, ...old].slice(0, 10));
    } catch (e) {
      setError(e instanceof TypeError ? "The server did not reply. Is it running?" : e.message);
    } finally {
      setWaiting(0);
    }
  }

  return (
    <main>
      <header>
        <h1>RBI Regulatory Q&amp;A</h1>
        <p>
          Answers from the Reserve Bank of India's Master Directions, each with the exact paragraph it comes from. If
          the directions don't answer your question, it says so.
        </p>
        <nav aria-label="Pages">
          {[["ask", "Ask"], ["results", "How well it works"]].map(([id, label]) => (
            <button key={id} aria-current={tab === id ? "page" : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {tab === "results" ? (
        <Results />
      ) : (
        <>
          <form onSubmit={(e) => { e.preventDefault(); submit(question); }}>
            <label htmlFor="q">Your question</label>
            <div className="row">
              <textarea
                id="q" value={question} minLength={5} maxLength={500} rows={2} required
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(question); } }}
              />
              <button className="primary" disabled={waiting > 0 || question.trim().length < 5}>Ask</button>
            </div>
          </form>
          {!history.length && (
            <ul className="examples">
              {EXAMPLES.map((text) => (
                <li key={text}><button onClick={() => submit(text)} disabled={waiting > 0}>{text}</button></li>
              ))}
            </ul>
          )}
          <div aria-live="polite">
            {waiting > 0 && (
              <p className="status">
                Searching 368 directions… {waiting} s
                {waiting > 5 && ". The free model limit can add a wait of up to about 20 seconds."}
              </p>
            )}
            {error && <p className="error">{error}</p>}
          </div>
          {history.map((result, i) => <Answer key={result.id} result={result} open={i === 0} />)}
        </>
      )}

      <footer>
        Source: RBI Master Directions, rbi.org.in, retrieved December 2026. Not legal advice: check the linked original.
      </footer>
    </main>
  );
}
