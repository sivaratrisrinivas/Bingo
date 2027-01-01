"use client";

import { FormEvent, useEffect, useState } from "react";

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
  error?: string;
};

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
    try {
      const params = new URLSearchParams(window.location.search);
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          visitor_id: visitorId(),
          opt_out: optOut,
          ref: params.get("ref") || undefined,
        }),
      });
      const body = (await res.json()) as SearchResponse;
      if (!res.ok) {
        setData(null);
        setError(body.error || "Search failed. Please try again.");
      } else {
        setData(body);
      }
    } catch {
      setError("Could not reach Bingo. Please try again.");
    } finally {
      setLoading(false);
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
        <p><a href="/results">Search evaluation results</a></p>
        Film details come from Wikidata (CC0). Plot summaries and introductions come from Wikipedia and are used under{" "}
        <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. Each card links to its Wikipedia article.
      </footer>
    </main>
  );
}
