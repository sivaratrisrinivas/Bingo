# Reviewing the Bingo eval cases

Thanks for doing this. The eval set has synthetic searches for films people half remember. Each answerable case has a proposed answer: the film the query was written from. Your review checks that the query is realistic and that the proposed film is really the right answer.

## What to review

- Dev split: every case, 130 in all (120 answerable and 10 unsupported).
- Test split: 112 cases. That is 82 flagged cases (adversarial sequel or remake cases, unsupported cases, cases where BM25 did not put the proposed film in its top 5, and cases where BM25, semantic and hybrid disagree on whether the proposed film is in the top 5) plus a random sample of 30. The other 18 test cases are marked optional.
- If more than 3 of the 30 sampled test cases turn out to be bad labels (more than 10%), review the rest of the test split too.

## How

Open `captain_review.html` in your browser. It works offline and saves your decisions in that browser. Or use `captain_review.csv` in a spreadsheet and fill in the last four columns.

For each case you see the query, the proposed film with a link to its Wikipedia page, a plot excerpt, and the top 5 from BM25, semantic and hybrid search, with the rank of the proposed film in each (the proposed film is marked with *).

Decide:

- **Keep** if the query reads like something a real person could type and the proposed film is the film it describes.
- **Edit** if the query is close but needs a fix. Write the corrected query in "edited query".
- **Reject** if the query gives away the title, does not point to the proposed film, is not a realistic search, or (for unsupported cases) actually describes a film that is in the catalog.

If other films fit the query equally well, add them under "other correct movies", as Wikidata ids or titles. Do not reject a hard case just because BM25 failed to find the film.

For adversarial cases, the related sequels, prequels or remakes are listed. Keep the case only if the query identifies the proposed film and not the related ones.

For unsupported cases (TV shows, films not in the catalog, nonsense, general recommendations, questions that are not movie searches), keep the case if no single film in the catalog is the right answer.

Keyboard shortcuts: `k` keep, `e` edit, `r` reject, `j` or right arrow next, left arrow previous.

When you finish, click "Download decisions (CSV)" and send back `captain_review_decisions.csv`.

## Please also check the tuples

`eval/m2/tuples.json` lists the dimension combinations used to write the queries: the 20 starter tuples from the plan and 22 written by a model. Please say if any combination looks unrealistic.
