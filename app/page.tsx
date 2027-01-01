"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

type Movie = {
  id: string;
  title: string;
  year: number | null;
  languages: string[];
  directors: string[];
  cast: string[];
  intro: string;
  wikipedia_url: string | null;
};

type SearchResponse = {
  search_id: string;
  mode: string;
  cache_hit: boolean;
  results: Movie[];
  explanation?: string | null;
  explanation_source?: string;
  error?: string;
};

const SEARCH_SUMMARY = "These are the closest matches from search. Read the summaries below to see if one is the movie you remember.";

const EXAMPLES = [
  "a man wakes up in a hotel and has notes written on his body because he cannot make new memories",
  "two friends meet by chance years later and one of them is an alien",
  "a boy raised by wolves in the jungle",
];

// Some browsers block localStorage. Keep the values in memory when that happens.
const memoryStore: Record<string, string> = {};
const memoryOnly = new Set<string>();

function readStored(key: string): string | null {
  if (memoryOnly.has(key)) {
    return memoryStore[key] ?? null;
  }
  try {
    return localStorage.getItem(key);
  } catch {
    return memoryStore[key] ?? null;
  }
}

function writeStored(key: string, value: string) {
  memoryStore[key] = value;
  try {
    localStorage.setItem(key, value);
    memoryOnly.delete(key);
  } catch {
    // The stored value may be out of date, so use memory until a write succeeds.
    memoryOnly.add(key);
  }
}

function visitorId(): string {
  const key = "bingo_visitor";
  let id = readStored(key);
  if (!id) {
    id = crypto.randomUUID();
    writeStored(key, id);
  }
  return id;
}

export default function Home() {
  const [query, setQuery] = useState("");
  const [optOut, setOptOut] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [feedbackNote, setFeedbackNote] = useState("");
  const [picked, setPicked] = useState("");
  const [showPicker, setShowPicker] = useState(false);
  const searchRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    setOptOut(readStored("bingo_opt_out") === "1");
  }, []);

  function changeOptOut(value: boolean) {
    setOptOut(value);
    writeStored("bingo_opt_out", value ? "1" : "0");
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    setFeedbackNote("");
    setShowPicker(false);
    searchRequest.current?.abort();
    const controller = new AbortController();
    searchRequest.current = controller;
    let received = false;
    try {
      const params = new URLSearchParams(window.location.search);
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/x-ndjson, application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          query,
          visitor_id: visitorId(),
          opt_out: optOut,
          ref: params.get("ref") || undefined,
        }),
      });
      if (res.ok && (res.headers.get("Content-Type") || "").includes("application/x-ndjson") && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let current: SearchResponse | null = null;

        function handleLine(line: string) {
          if (!line.trim()) return;
          const item = JSON.parse(line);
          if (current === null) {
            current = item as SearchResponse;
            received = true;
            setData(current);
            setLoading(false);
          } else {
            current = {
              ...current,
              explanation: item.explanation || SEARCH_SUMMARY,
              explanation_source: item.explanation_source,
            };
            setData(current);
          }
        }

        while (true) {
          const { value, done } = await reader.read();
          if (controller.signal.aborted) return;
          buffer += decoder.decode(value, { stream: !done });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) handleLine(line);
          if (done) break;
        }
        handleLine(buffer);
        if (!current) throw new Error("Empty search response");
        const final = current as SearchResponse;
        if (final.results.length > 0 && !final.explanation) {
          setData({ ...final, explanation: SEARCH_SUMMARY, explanation_source: "retrieval" });
        }
      } else {
        const body = (await res.json()) as SearchResponse;
        if (controller.signal.aborted) return;
        if (!res.ok) {
          setData(null);
          setError(body.error || "Search failed. Please try again.");
        } else {
          setData(body.explanation ? body : { ...body, explanation: SEARCH_SUMMARY, explanation_source: "retrieval" });
        }
      }
    } catch {
      if (controller.signal.aborted) return;
      if (received) {
        setData((previous) =>
          previous ? { ...previous, explanation: SEARCH_SUMMARY, explanation_source: "retrieval" } : previous,
        );
      } else {
        setError("Could not reach Bingo. Please try again.");
      }
    } finally {
      if (searchRequest.current === controller) setLoading(false);
    }
  }

  async function sendFeedback(kind: string, movieId?: string, pickedTitle?: string) {
    if (!data) return;
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          search_id: data.search_id,
          kind,
          movie_id: movieId,
          picked_title: pickedTitle,
        }),
      });
      if (!res.ok) {
        setFeedbackNote("Could not save that. Please try again.");
        return;
      }
      if (kind === "none_of_these") {
        setShowPicker(true);
        setFeedbackNote("Thanks. If you know the movie, you can name it below.");
      } else {
        setFeedbackNote("Thanks, that helps.");
        setShowPicker(false);
      }
    } catch {
      setFeedbackNote("Could not save that. Please try again.");
    }
  }

  return (
    <main>
      <h1>Bingo</h1>
      <p className="tagline">Find the movie you half remember.</p>

      <form className="search" onSubmit={onSubmit}>
        <label htmlFor="query">Describe what you remember: a scene, a character, a feeling.</label>
        <textarea
          id="query"
          value={query}
          maxLength={600}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={EXAMPLES[0]}
        />
        <button className="primary" type="submit" disabled={loading}>
          {loading ? "Searching..." : "Find the movie"}
        </button>
        <div className="privacy">
          <p>
            Searches are saved anonymously for 30 days to improve results. Please do not enter personal details.
          </p>
          <label>
            <input type="checkbox" checked={optOut} onChange={(e) => changeOptOut(e.target.checked)} />
            Do not save the text of my searches.
          </label>
        </div>
      </form>

      {error && <p className="status error">{error}</p>}

      {data && (
        <section aria-live="polite">
          {data.results.length === 0 ? (
            <p className="status">No matches this time. Try adding another detail you remember.</p>
          ) : (
            <>
            <p className="status" aria-live="polite">
              {data.explanation || (data.explanation === undefined && data.explanation_source === undefined
                ? "Checking the top match..."
                : SEARCH_SUMMARY)}
            </p>
            <ol className="cards">
              {data.results.slice(0, 5).map((movie) => (
                <li className="card" key={movie.id}>
                  <h2>
                    {movie.title}
                    {movie.year ? ` (${movie.year})` : ""}
                  </h2>
                  <p className="meta">
                    {[movie.languages.join(", "), movie.directors.length ? `Directed by ${movie.directors.join(", ")}` : ""]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                  {movie.intro && <p>{movie.intro}</p>}
                  <div className="actions">
                    {movie.wikipedia_url && (
                      <a href={movie.wikipedia_url} target="_blank" rel="noreferrer">
                        Wikipedia
                      </a>
                    )}
                    <button type="button" onClick={() => sendFeedback("this_is_the_one", movie.id)}>
                      This is the one
                    </button>
                  </div>
                </li>
              ))}
            </ol>
            </>
          )}
          <div className="actions">
            <button type="button" onClick={() => sendFeedback("none_of_these")}>
              None of these
            </button>
          </div>
          {showPicker && (
            <form
              className="search"
              onSubmit={(e) => {
                e.preventDefault();
                if (picked.trim()) sendFeedback("picked_movie", undefined, picked.trim());
              }}
            >
              <label htmlFor="picked">Which movie did you mean?</label>
              <input id="picked" value={picked} onChange={(e) => setPicked(e.target.value)} maxLength={200} />
              <button type="submit">Save the movie I meant</button>
            </form>
          )}
          {feedbackNote && <p className="status">{feedbackNote}</p>}
        </section>
      )}

      <footer>
        Film details come from Wikidata (CC0). Plot summaries and introductions come from Wikipedia and are used under{" "}
        <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. Each card links to its Wikipedia article.
      </footer>
    </main>
  );
}
