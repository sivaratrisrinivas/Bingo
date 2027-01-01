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
  error?: string;
  submitted_query?: string;
};

type ExplainResponse = {
  search_id: string;
  explanation: string | null;
  explanation_source: string;
  explanation_fallback_reason?: string | null;
};

const EXAMPLES = [
  "a man wakes up in a hotel and has notes written on his body because he cannot make new memories",
  "two friends meet by chance years later and one of them is an alien",
  "a boy raised by wolves in the jungle",
];

const FALLBACK_EXPLANATION =
  "These are the closest matches from search. Read the summaries below to see if one is the movie you remember.";
const OPT_OUT_EXPLANATION =
  "Search text opt-out is on, so Bingo skipped the AI explanation. Read the summaries below to see if one is the movie you remember.";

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

function readReferral(): string | undefined {
  try {
    const params = new URLSearchParams(window.location.search);
    const raw = params.get("ref") || params.get("utm_source") || "";
    const clean = raw.trim().replace(/[^a-zA-Z0-9._-]/g, "").slice(0, 64);
    if (clean) {
      memoryStore["bingo_ref"] = clean;
      try {
        sessionStorage.setItem("bingo_ref", clean);
      } catch {
        // Ignore sessionStorage errors.
      }
      return clean;
    }
    try {
      const saved = sessionStorage.getItem("bingo_ref");
      if (saved) return saved;
    } catch {
      // Ignore sessionStorage errors.
    }
    return memoryStore["bingo_ref"] || undefined;
  } catch {
    return memoryStore["bingo_ref"] || undefined;
  }
}

export default function Home() {
  const [query, setQuery] = useState("");
  const [optOut, setOptOut] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [explanation, setExplanation] = useState<string | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [feedbackNote, setFeedbackNote] = useState("");
  const [picked, setPicked] = useState("");
  const [showPicker, setShowPicker] = useState(false);
  const [confirmedMovie, setConfirmedMovie] = useState<Movie | null>(null);
  const [includeQueryInShare, setIncludeQueryInShare] = useState(false);
  const [shareNote, setShareNote] = useState("");
  const explainController = useRef<AbortController | null>(null);
  const optOutRef = useRef(false);

  useEffect(() => {
    const storedOptOut = readStored("bingo_opt_out") === "1";
    setOptOut(storedOptOut);
    optOutRef.current = storedOptOut;
    readReferral();
  }, []);

  function changeOptOut(value: boolean) {
    setOptOut(value);
    optOutRef.current = value;
    writeStored("bingo_opt_out", value ? "1" : "0");
  }

  async function fetchExplanation(searchId: string) {
    if (explainController.current) {
      explainController.current.abort();
    }
    // Use the current choice, not the one from when the search was submitted.
    if (optOutRef.current) {
      setExplaining(false);
      setExplanation(OPT_OUT_EXPLANATION);
      return;
    }
    const controller = new AbortController();
    explainController.current = controller;
    setExplaining(true);
    setExplanation(null);
    try {
      const res = await fetch("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({ search_id: searchId }),
      });
      if (controller.signal.aborted) return;
      if (!res.ok) {
        setExplanation(FALLBACK_EXPLANATION);
        return;
      }
      const body = (await res.json()) as ExplainResponse;
      if (controller.signal.aborted) return;
      setExplanation(body.explanation || FALLBACK_EXPLANATION);
    } catch {
      if (controller.signal.aborted) return;
      setExplanation(FALLBACK_EXPLANATION);
    } finally {
      if (explainController.current === controller) {
        setExplaining(false);
      }
    }
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) return;
    if (explainController.current) {
      explainController.current.abort();
    }
    setLoading(true);
    setError("");
    setFeedbackNote("");
    setShowPicker(false);
    setConfirmedMovie(null);
    setIncludeQueryInShare(false);
    setShareNote("");
    setExplanation(null);
    setExplaining(false);

    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          visitor_id: visitorId(),
          opt_out: optOut,
          ref: readReferral(),
        }),
      });
      const body = (await res.json()) as SearchResponse;
      if (!res.ok) {
        setData(null);
        setError(body.error || "Search failed. Please try again.");
      } else {
        setData({ ...body, submitted_query: trimmed });
        if (body.results.length > 0) {
          void fetchExplanation(body.search_id);
        }
      }
    } catch {
      setError("Could not reach Bingo. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  async function sendFeedback(kind: string, movie?: Movie, pickedTitle?: string) {
    if (!data) return;
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          search_id: data.search_id,
          kind,
          movie_id: movie?.id,
          picked_title: pickedTitle,
        }),
      });
      if (!res.ok) {
        setFeedbackNote("Could not save that. Please try again.");
        return;
      }
      if (kind === "none_of_these") {
        setShowPicker(true);
        setConfirmedMovie(null);
        setFeedbackNote("Thanks. If you know the movie, you can name it below.");
      } else if (kind === "this_is_the_one" && movie) {
        setConfirmedMovie(movie);
        setIncludeQueryInShare(false);
        setShareNote("");
        setShowPicker(false);
        setFeedbackNote("Thanks, glad Bingo found it.");
      } else {
        setFeedbackNote("Thanks, that helps.");
        setShowPicker(false);
      }
    } catch {
      setFeedbackNote("Could not save that. Please try again.");
    }
  }

  function buildShareText(movie: Movie, includeQuery: boolean): string {
    const origin = typeof window !== "undefined" ? window.location.origin : "https://bingo-liart-gamma-90.vercel.app";
    const label = movie.year ? `${movie.title} (${movie.year})` : movie.title;
    const searchedQuery = data?.submitted_query;
    if (includeQuery && searchedQuery) {
      return `Found it with Bingo: ${label} from "${searchedQuery}". ${origin}`;
    }
    return `Found it with Bingo: ${label}. ${origin}`;
  }

  async function copyShareText() {
    if (!confirmedMovie) return;
    const text = buildShareText(confirmedMovie, includeQueryInShare);
    try {
      await navigator.clipboard.writeText(text);
      setShareNote("Copied to clipboard.");
    } catch {
      setShareNote("Could not copy automatically. Select the text above to copy.");
    }
  }

  async function nativeShare() {
    if (!confirmedMovie || typeof navigator === "undefined" || !navigator.share) return;
    const text = buildShareText(confirmedMovie, includeQueryInShare);
    try {
      await navigator.share({ title: "Bingo", text });
    } catch {
      // User dismissed share sheet.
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
            Your search text is sent to Groq to write the explanation.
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
              <p className="status explanation" aria-live="polite">
                {explaining ? "Checking the top match..." : explanation || FALLBACK_EXPLANATION}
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
                      <button type="button" onClick={() => sendFeedback("this_is_the_one", movie)}>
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
          {confirmedMovie && (
            <div className="share-box">
              <p className="share-preview">{buildShareText(confirmedMovie, includeQueryInShare)}</p>
              <label className="share-toggle">
                <input
                  type="checkbox"
                  checked={includeQueryInShare}
                  onChange={(e) => {
                    setIncludeQueryInShare(e.target.checked);
                    setShareNote("");
                  }}
                />
                Include my description in the shared text
              </label>
              <div className="actions">
                <button type="button" onClick={copyShareText}>
                  Copy share text
                </button>
                {typeof navigator !== "undefined" && "share" in navigator && (
                  <button type="button" onClick={nativeShare}>
                    Share
                  </button>
                )}
              </div>
              {shareNote && <p className="meta">{shareNote}</p>}
            </div>
          )}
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
