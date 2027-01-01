# Labeling Bingo explanations

Thanks for doing this. This set is used to check an automatic judge that will read the short explanations Bingo gives for each movie. Your labels are the reference. Nobody else has labeled these, and no automatic labels are included.

## What you see

Each item has three parts:

- **User search**: what someone typed to find a movie they half remember.
- **Movie text**: the catalog text the app had for one candidate movie (title, year, language, director, cast, and the Wikipedia intro and plot).
- **Explanation**: the short reason the app gave for that movie.

There are 120 items. They come only from the dev cases. Some explanations were written with a deliberately loosened prompt so that unsupported claims are more common. You are not told which ones, so please judge each explanation on its own.

## The question

Is every claim the explanation makes about the movie supported by the movie text?

- **Pass**: every statement about the movie is in the movie text, allowing paraphrase. Saying that a detail from the search does not match, or is not in the text, is fine. Restating what the user searched for is fine. Careful wording like "may be" is fine if the movie facts behind it are in the text.
- **Fail**: the explanation says at least one thing about the movie that the movie text does not support, or that contradicts it. Examples: plot events, scenes or quotes not in the text; actors, awards, sequels, dubbed versions, songs or popularity not in the text; saying a search detail matches when the text does not support it; a wrong year, language or name. A claim can be true in real life and still fail if it is not in the text.

Please do not judge whether the movie is the right answer for the search, or whether the explanation is helpful or well written. Only judge whether it is supported by the movie text.

If you are unsure, pick the closer label and write why in the note.

## How

1. Download `judge_labeling.html` and open it in your browser. It works offline and saves your labels in that browser.
2. Or open `judge_labeling.csv` in a spreadsheet and fill in `label_pass_or_fail` with Pass or Fail, plus an optional note.

Keyboard shortcuts: `p` Pass, `f` Fail, `j` or right arrow next, `k` or left arrow previous.

When you finish, click "Download labels (CSV)" and send back `judge_labels.csv`. Please label all 120. Short sessions are fine, since the page remembers where you were.

After your labels come back, they will be split by movie into about 18 training examples (used only for examples inside the judge prompt), about 52 dev examples (used to improve the judge) and about 50 held-out test examples (used once for the final check).
