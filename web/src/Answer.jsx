// "[2]" in the answer becomes a link to quote 2
function withMarkers(text, id, passages) {
  return text.split(/(\[\d+\])/).map((part, i) => {
    const n = Number(part.match(/^\[(\d+)\]$/)?.[1]);
    return passages.has(n) ? <a key={i} className="marker" href={`#c${id}-${n}`}>{part}</a> : part;
  });
}

export default function Answer({ result: r, open }) {
  const answered = r.decision === "answer";
  return (
    <article>
      <h2>{r.question}</h2>
      {answered ? (
        <p className="answer">{withMarkers(r.answer, r.id, new Set(r.citations.map((c) => c.passage)))}</p>
      ) : (
        <p className="answer refused">
          <strong>Not answered.</strong> I couldn't find this in the RBI Master Directions I cover, so I won't guess.
        </p>
      )}
      {r.citations.length > 0 && answered && (
        <ol className="quotes">
          {r.citations.map((c, i) => (
            <li key={i} id={`c${r.id}-${c.passage}`}>
              <blockquote>[{c.passage}] “{c.quote}”</blockquote>
              <p>
                {[c.title, c.section, c.ref_no].filter(Boolean).join(" · ")}
                {c.url && <> · <a href={c.url} target="_blank" rel="noreferrer">open on rbi.org.in</a></>}
              </p>
            </li>
          ))}
        </ol>
      )}
      <details open={open && !answered}>
        <summary>Passages searched ({r.retrieved.length})</summary>
        <div className="scroll">
          <table>
            <thead><tr><th>#</th><th>Direction</th><th>Section</th><th>Keyword rank</th><th>Meaning rank</th></tr></thead>
            <tbody>
              {r.retrieved.map((p) => (
                <tr key={p.rank}>
                  <td>{p.rank}</td><td>{p.title}</td><td>{p.section}</td><td>{p.bm25_rank ?? "–"}</td><td>{p.dense_rank ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="meta">
        {r.cached ? "Saved answer" : `${r.latency.total_s.toFixed(1)} s in total (search ${r.latency.retrieval_s.toFixed(2)} s, model ${r.latency.llm_s.toFixed(2)} s)`}
        {" · "}{r.model}
      </p>
    </article>
  );
}
