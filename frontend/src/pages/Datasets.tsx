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
        <div className="panel-heading">
          <div>
            <span className="eyebrow">CORPUS</span>
            <h2>Prepared datasets</h2>
          </div>
          <button className="button button-quiet" onClick={() => datasets.reload()}>
            Refresh
          </button>
        </div>
        {(datasets.data ?? []).length === 0 ? (
          <p className="muted">
            No prepared datasets. Use <code>./train.sh --offline PATH</code> for local text or
            <code> ./train.sh --online SOURCE --confirm</code> to fetch an approved source.
          </p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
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
                    className={dataset.name === selected ? "selected" : undefined}
                    onClick={() => setSelected(dataset.name)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setSelected(dataset.name);
                      }
                    }}
                    tabIndex={0}
                    aria-selected={dataset.name === selected}
                  >
                    <td>
                      {dataset.name === selected ? "▸ " : ""}
                      {dataset.name}
                    </td>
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
          </div>
        )}
        {datasets.error ? <p className="error">{datasets.error}</p> : null}
      </div>

      {selected ? (
        <div className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">MANIFEST</span>
              <h2>{selected}</h2>
            </div>
          </div>
          {manifest.loading ? <p className="muted">Loading manifest…</p> : null}
          {manifest.error ? <p className="notice error">{manifest.error}</p> : null}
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
      setProblem(
        result.documents.length === 0
          ? "No supported files were found at that path."
          : null,
      );
      knowledge.reload();
      setHits([]);
      setQuery("");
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
      <div className="panel-heading">
        <div>
          <span className="eyebrow">KNOWLEDGE</span>
          <h2>Retrieval index</h2>
        </div>
        <button className="button button-quiet" onClick={() => knowledge.reload()}>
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

      <div className="form-row">
        <label className="field-label" htmlFor="knowledge-path">
          INDEX A FILE OR FOLDER
        </label>
        <div className="row">
          <input
            id="knowledge-path"
            aria-label="Files or directories to index"
            placeholder="/path/to/notes or /path/to/folder"
            value={entry}
            onChange={(event) => setEntry(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void ingest();
              }
            }}
            style={{ flex: 1 }}
          />
          <button className="button button-primary" onClick={() => void ingest()} disabled={busy || !entry.trim()}>
            {busy ? "Indexing…" : "Index"}
          </button>
        </div>
        <p className="field-hint">Use a comma to index multiple paths. Indexed passages become available to chat retrieval.</p>
      </div>

      <div className="form-row">
        <label className="field-label" htmlFor="knowledge-search">
          SEARCH PASSAGES
        </label>
        <div className="row">
          <input
            id="knowledge-search"
            aria-label="Search indexed passages"
            placeholder="Search your indexed documents"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                void search();
              }
            }}
            style={{ flex: 1 }}
          />
          <button className="button button-quiet" onClick={() => void search()} disabled={!query.trim()}>
            Search
          </button>
        </div>
      </div>
      {problem ? <p className="notice error">{problem}</p> : null}

      {hits.length > 0 ? (
        <div className="table-scroll">
          <table className="data-table" style={{ marginTop: 12 }}>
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
        </div>
      ) : null}

      <h3>Indexed documents</h3>
      {(knowledge.data?.documents ?? []).length === 0 ? (
        <p className="muted">Nothing indexed yet.</p>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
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
                    <button className="button button-quiet" onClick={() => void forget(document.id)}>
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {knowledge.error ? <p className="error">{knowledge.error}</p> : null}
    </div>
  );
}
