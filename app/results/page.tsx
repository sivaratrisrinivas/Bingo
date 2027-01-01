import type { Metadata } from "next";
import Link from "next/link";
import data from "./data.json";
import styles from "./results.module.css";

export const metadata: Metadata = {
  title: "Bingo search results",
  description: "Evaluation results for Bingo movie search, 2 January 2027.",
};

type Row = (typeof data.final)[number];

function ResultsTable({ caption, rows }: { caption: string; rows: Row[] }) {
  return (
    <div className={styles.scroll} role="region" aria-label={caption} tabIndex={0}>
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">System</th>
            <th scope="col">Recall@5</th>
            <th scope="col">Recall@20</th>
            <th scope="col">Recall@50</th>
            <th scope="col">MRR@10</th>
            <th scope="col">Comparison hits@5</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th scope="row">{r.name}</th>
              <td>{r.r5}</td>
              <td>{r.r20}</td>
              <td>{r.r50}</td>
              <td>{r.mrr}</td>
              <td>{r.comparison}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const repo = "https://github.com/sivaratrisrinivas/Bingo/blob/m4-ranking";

export default function ResultsPage() {
  return (
    <main className={styles.page}>
      <p><Link href="/">Back to Bingo search</Link></p>
      <h1>Bingo search results</h1>
      <p className="tagline">Results from 2 January 2027 (IST)</p>

      <p>
        BM25 matches the words in a query. Semantic search compares the meaning of the query with film descriptions,
        using hosted bge-m3 embeddings. Reciprocal rank fusion, or RRF, combines the two lists. Equal RRF gives both
        lists the same weight. Weighted RRF gives BM25 a weight of 1 and semantic search a weight of 0.1. Both use
        k = 60 and the top 50 films from each list.
      </p>
      <p>
        Recall@k is the share of queries for which the correct film appears in the first k results. MRR@10 averages
        1 divided by the position of the correct film, or 0 if that film is below position 10. The comparison column
        counts correct films in the top 5 for queries such as &quot;like The Matrix but with a drug&quot;.
      </p>

      <h2>Final results on the frozen test split</h2>
      <ResultsTable caption="120 answerable test queries" rows={data.final} />
      <p>
        Weighted RRF is the default in this version. It found the correct film in the top 5 for 103 of 120 test
        queries. Equal RRF found 95, and BM25 found 102.
      </p>

      <div className={styles.scroll} role="region" aria-label="Differences on the test split" tabIndex={0}>
        <table>
          <caption>Differences on the test split</caption>
          <thead>
            <tr>
              <th scope="col">Comparison</th>
              <th scope="col">Metric</th>
              <th scope="col">Difference</th>
              <th scope="col">95% confidence interval</th>
              <th scope="col">Queries improved / worsened</th>
            </tr>
          </thead>
          <tbody>
            {data.deltas.map((d) => (
              <tr key={d.name + d.metric}>
                <th scope="row">{d.name}</th>
                <td>{d.metric}</td>
                <td>{d.diff}</td>
                <td>{d.ci}</td>
                <td>{d.changed}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        The confidence intervals come from a paired bootstrap with 10,000 resamples of the same queries.
      </p>
      <p>
        Weighted RRF and BM25 tie on MRR@10 within the margin of error. Weighted RRF scored 0.7883 and BM25 scored
        0.7944. The confidence interval for that difference includes zero, as does the interval for the recall@5
        difference between these two systems. Weighted RRF improves on equal RRF at the top of the list, but equal
        RRF still has the highest recall@20 on test, with 110 of 120 queries.
      </p>

      <div className={styles.scroll} role="region" aria-label="Test results by remembered clue" tabIndex={0}>
        <table>
          <caption>Test queries with the correct film in the top 5, by the clue remembered</caption>
          <thead>
            <tr>
              <th scope="col">Remembered clue</th>
              <th scope="col">BM25</th>
              <th scope="col">Equal RRF</th>
              <th scope="col">Weighted RRF</th>
            </tr>
          </thead>
          <tbody>
            {data.clues.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{c.bm25}</td>
                <td>{c.equal_rrf}</td>
                <td>{c.weighted_rrf}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Initial baselines and dev experiments</h2>
      <ResultsTable caption="Initial dev baselines and later dev experiments" rows={data.dev} />
      <ResultsTable caption="Initial semantic search baseline on the test split" rows={[data.semantic]} />
      <p>
        BM25 and equal RRF were also part of the initial test baseline. Their test numbers are the same ones shown in
        the final test table above.
      </p>
      <p>
        We tried query rewriting, removing the film named in a comparison, and a hosted reranker on dev. The Groq
        query rewrite raised dev recall@5 from 106 to 107 of 120 queries. The confidence interval for that change was
        -0.0167 to +0.0417. None of these changes clearly improved weighted RRF, so the app does not use them.
      </p>

      <h2>Latency and cost</h2>
      <p>
        Weighted RRF makes no extra model calls. On dev, the Groq gpt-oss-20b rewrite took a median of 362.4 ms over
        24 successful calls and used an average of 239.5 input tokens and 97.8 output tokens. It ran on the free tier,
        which ran out of its daily allowance of 200,000 tokens during the experiment. The Cloudflare
        bge-reranker-base model took a median of 259.25 ms over 130 dev calls and used an average of 2.2665 neurons
        per call.
      </p>

      <h2>How the evaluation set was built</h2>
      <p>
        The evaluation set has 260 queries and uses a catalog of 5,000 films. We picked 240 films across popular,
        middle and obscure films, with half Indian and half from elsewhere. A language model wrote one query per film,
        varying the clue the person remembers, the kind of memory error and the writing style. Some queries contain a
        wrong year, a wrong actor or a misspelled word. The adversarial queries distinguish films from their sequels,
        prequels or remakes.
      </p>
      <p>
        Automatic checks filtered out queries that gave away the title, copied the plot or duplicated another query.
        A model rated how realistic each query was, and we kept scores of 4 or 5 out of 5. We added 10 handwritten
        queries to each split that do not match a film in the catalog, such as questions about TV shows or nonsense
        text.
      </p>
      <div className={styles.scroll} role="region" aria-label="Evaluation splits" tabIndex={0}>
        <table>
          <caption>Evaluation set m2-v1</caption>
          <thead>
            <tr>
              <th scope="col">Split</th>
              <th scope="col">Total</th>
              <th scope="col">Synthetic, answerable</th>
              <th scope="col">Handwritten, unsupported</th>
              <th scope="col">Real user queries</th>
              <th scope="col">Adversarial</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Dev</th>
              <td>130</td><td>120</td><td>10</td><td>0</td><td>8</td>
            </tr>
            <tr>
              <th scope="row">Test</th>
              <td>130</td><td>120</td><td>10</td><td>0</td><td>12</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        The adversarial queries are a subset of the answerable ones. Retrieval scores use only the 120 answerable
        queries in each split.
      </p>
      <p>
        We split the films into dev and test, so no target film appears in both splits. Dev was used to find errors
        and choose settings. The test split was frozen and checked against a saved SHA-256 hash. The initial baseline
        ran on test first, after an earlier BM25-only test run. The final M4 test run then compared BM25, equal RRF and
        the weighted RRF settings chosen on dev. We did not change the settings after seeing the final results.
      </p>
      <p>
        All retrieval scores on this page compare the returned films with the labeled correct film. Validation of the
        LLM judge against human labels is pending.
      </p>
      <p>
        The full numbers are in the <a href={repo + "/eval/m2/results/BASELINE.md"}>initial baseline report</a> and
        the <a href={repo + "/eval/m4/REPORT.md"}>M4 ranking report</a>.
      </p>

      <footer>
        Film details come from Wikidata (CC0). Plot summaries and introductions come from Wikipedia and are used under{" "}
        <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.{" "}
        <Link href="/">Find a film on the search page</Link>, where each film card links to its Wikipedia article.
      </footer>
    </main>
  );
}
