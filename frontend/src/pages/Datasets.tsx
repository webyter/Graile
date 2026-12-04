import { useState } from "react";
import {
  api,
  type DatasetSummary,
  type DocumentSummary,
  type KnowledgeStats,
  type SearchHit,
} from "../api";
import { formatBytes, formatCount, formatWhen, useApi } from "../hooks";

export function DatasetsPage() {
  const datasets = useApi<DatasetSummary[]>(() => api.datasets(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const manifest = useApi<Record<string, unknown> | null>(
    () => (selected ? api.dataset(selected) : Promise.resolve(null)),
    [selected],
  );

  return (
    <>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>Prepared datasets</h2>
          <button className="ghost" onClick={() => datasets.reload()}>
            Refresh
          </button>
        </div>
        {(datasets.data ?? []).length === 0 ? (
          <p className="muted">
            Nothing prepared yet. <code>graile dataset prepare smoke</code> writes one.
          </p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>dataset</th>
                <th>documents</th>
                <th>text</th>
                <th>splits</th>
                <th>created</th>
              </tr>
            </thead>
            <tbody>
              {(datasets.data ?? []).map((dataset) => (
                <tr
                  key={dataset.name}
                  onClick={() => setSelected(dataset.name)}
                  style={{ cursor: "pointer" }}
                >
                  <td>{dataset.name === selected ? "▸ " : ""}{dataset.name}</td>
                  <td>{formatCount(dataset.documents)}</td>
                  <td>{formatBytes(dataset.bytes)}</td>
                  <td className="muted">
                    {Object.entries(dataset.splits)
                      .map(([split, count]) => `${split} ${count}`)
                      .join(", ") || "—"}
                  </td>
                  <td className="muted">{formatWhen(dataset.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {datasets.error ? <p className="error">{datasets.error}</p> : null}
      </div>

      {selected ? (
        <div className="panel">
          <h2>{selected} manifest</h2>
          {manifest.loading ? <p className="muted">reading the manifest…</p> : null}
          {manifest.error ? <p className="error">{manifest.error}</p> : null}
          {manifest.data ? <pre>{JSON.stringify(manifest.data, null, 2)}</pre> : null}
        </div>
      ) : null}

      <KnowledgePanel />
    </>
  );
}

function KnowledgePanel() {
  const knowledge = useApi<{ stats: KnowledgeStats; documents: DocumentSummary[] }>(
    () => api.knowledge(),
    [],
  );
  const [entry, setEntry] = useState("");
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const ingest = async () => {
    const paths = entry
      .split(",")
      .map((part) => part.trim())
      .filter(Boolean);
    if (paths.length === 0) {
      return;
    }
    setBusy(true);
    try {
      const result = await api.ingest(paths);
      setEntry("");
      setProblem(null);
      knowledge.reload();
      setHits([]);
      setQuery("");
      setProblem(
        result.documents.length === 0
          ? "no supported file was found at that path"
          : null,
      );
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  const search = async () => {
    if (!query.trim()) {
      return;
    }
    try {
      setHits(await api.searchKnowledge(query));
      setProblem(null);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  const forget = async (id: number) => {
    try {
      await api.forgetDocument(id);
      knowledge.reload();
      setHits([]);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  const stats = knowledge.data?.stats;

  return (
    <div className="panel">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2>Retrieval index</h2>
        <button className="ghost" onClick={() => knowledge.reload()}>
          Refresh
        </button>
      </div>
      <p className="muted">
        BM25 over passages built from your own files. Lexical, offline, and no
        pretrained embeddings.
      </p>
      {stats ? (
        <div className="grid" style={{ marginTop: 10 }}>
          <div className="stat">
            <div className="value">{formatCount(stats.documents)}</div>
            <div className="label">documents</div>
          </div>
          <div className="stat">
            <div className="value">{formatCount(stats.chunks)}</div>
            <div className="label">passages</div>
          </div>
          <div className="stat">
            <div className="value">{formatCount(stats.unique_terms)}</div>
            <div className="label">terms</div>
          </div>
          <div className="stat">
            <div className="value">{stats.mean_chunk_terms.toFixed(1)}</div>
            <div className="label">terms per passage</div>
          </div>
        </div>
      ) : null}

      <div className="row" style={{ marginTop: 12 }}>
        <input
          value={entry}
          placeholder="file or directory to index, comma separated"
          onChange={(event) => setEntry(event.target.value)}
          style={{ flex: 1 }}
        />
        <button className="action" onClick={() => void ingest()} disabled={busy || !entry.trim()}>
          {busy ? "indexing…" : "Index"}
        </button>
      </div>

      <div className="row" style={{ marginTop: 10 }}>
        <input
          value={query}
          placeholder="search indexed passages"
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              void search();
            }
          }}
          style={{ flex: 1 }}
        />
        <button className="ghost" onClick={() => void search()} disabled={!query.trim()}>
          Search
        </button>
      </div>
      {problem ? <p className="error">{problem}</p> : null}

      {hits.length > 0 ? (
        <table style={{ marginTop: 12 }}>
          <thead>
            <tr>
              <th>score</th>
              <th>passage</th>
              <th>text</th>
            </tr>
          </thead>
          <tbody>
            {hits.map((hit) => (
              <tr key={hit.chunk_id}>
                <td>{hit.score.toFixed(3)}</td>
                <td className="muted">
                  {hit.title} #{hit.ordinal}
                </td>
                <td>{hit.text.slice(0, 240)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}

      <h3>Indexed documents</h3>
      {(knowledge.data?.documents ?? []).length === 0 ? (
        <p className="muted">Nothing indexed yet.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>path</th>
              <th>passages</th>
              <th>size</th>
              <th>indexed</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {(knowledge.data?.documents ?? []).map((document) => (
              <tr key={document.id}>
                <td>{document.path}</td>
                <td>{formatCount(document.chunks)}</td>
                <td className="muted">{formatBytes(document.bytes)}</td>
                <td className="muted">{formatWhen(document.indexed_at)}</td>
                <td>
                  <button className="ghost" onClick={() => void forget(document.id)}>
                    Remove
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {knowledge.error ? <p className="error">{knowledge.error}</p> : null}
    </div>
  );
}
