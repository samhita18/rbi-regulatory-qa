import { useEffect, useState } from "react";

const percent = (x) => `${(100 * x).toFixed(1)}%`;

export default function Results() {
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch("/api/evaluation").then((r) => (r.ok ? r.json() : Promise.reject())).then(setData, () => setFailed(true));
  }, []);
  if (failed) return <p className="error">The evaluation results could not be loaded.</p>;
  if (!data) return <p className="status">Loading…</p>;
  const e = data.end_to_end;
  const rows = [
    ["Questions it should answer, and did", percent(e.coverage_answerable)],
    ["Correct when it answered", percent(e.accuracy_when_answered)],
    ["Cited the right paragraph", percent(e.cites_gold_evidence)],
    ["Out-of-scope questions it refused", percent(e.correct_abstention_unanswerable)],
  ];
  return (
    <section>
      <h2>Test results</h2>
      <p>
        {e.n_answerable} questions the directions answer and {e.n_unanswerable} they don't, kept apart from the ones used
        for tuning. A second model graded the answers against reference answers.
      </p>
      <table className="wide">
        <tbody>{rows.map(([label, value]) => <tr key={label}><th scope="row">{label}</th><td>{value}</td></tr>)}</tbody>
      </table>
      <h2>Finding the right paragraph</h2>
      <p>How often the right paragraph is among the results, over {data.retrieval.hybrid.n} questions.</p>
      <table className="wide">
        <thead><tr><th>Search</th><th>Top 1</th><th>Top 6</th><th>Top 10</th></tr></thead>
        <tbody>
          {[["bm25", "Keywords"], ["dense", "Meaning (embeddings)"], ["hybrid", "Both combined"]].map(([key, label]) => (
            <tr key={key}>
              <th scope="row">{label}</th>
              {["Hit@1", "Hit@6", "Hit@10"].map((k) => <td key={k}>{percent(data.retrieval[key][k])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
