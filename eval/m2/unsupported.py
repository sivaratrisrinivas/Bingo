"""Unsupported cases: the request has no single correct film in the catalog.

Ten per split, covering TV shows, films missing from the catalog, nonsense, general
recommendations and questions that are not movie searches. Written by hand, then checked
against the catalog titles so that "absent" films really are absent.
"""

UNSUPPORTED = [
    # dev
    ("dev", "tv show", "the series where a chemistry teacher starts cooking meth in a camper van"),
    ("dev", "tv show", "sitcom about six friends hanging out in a new york coffee shop, I think it was on tv not a movie"),
    ("dev", "tv show", "korean show about people in green tracksuits playing deadly kids games for money"),
    ("dev", "film not in catalog", "stop motion animated film where a girl finds a small door to another world and the people there have buttons for eyes"),
    ("dev", "film not in catalog", "malayalam movie where a man pretends to be a pilot and falls for a nurse, came out around 2023 I think"),
    ("dev", "nonsense", "asdf qwerty purple monkey dishwasher"),
    ("dev", "nonsense", "banana banana 1234 ???"),
    ("dev", "general recommendation", "suggest something good to watch tonight"),
    ("dev", "general recommendation", "best comedy movies for a family weekend"),
    ("dev", "not a movie search", "what is the weather in bangalore tomorrow"),
    # test
    ("test", "tv show", "show about a paper company office with a boss who tells bad jokes, the american one"),
    ("test", "tv show", "tv series where kids ride bikes and fight a monster in a small town in the 80s"),
    ("test", "tv show", "hindi web series about a small town cop solving a murder case, not a film"),
    ("test", "film not in catalog", "animated movie about a rat who wants to be a chef in paris"),
    ("test", "film not in catalog", "old telugu film from the 1950s about a sculptor in love with a princess, he carves a statue of her"),
    ("test", "nonsense", "lorem ipsum dolor sit amet"),
    ("test", "nonsense", "xkcd plugh zzz 0000"),
    ("test", "general recommendation", "recommend a feel good movie for my parents"),
    ("test", "general recommendation", "top 10 horror films of all time"),
    ("test", "not a movie search", "how do I reset my wifi router"),
]

# Why two of the first drafts were replaced:
# - "a stop motion film about a dog named after a fruit who works on a pirate ship" points at
#   The Pirates! In an Adventure with Scientists!, which is in the catalog.
# - "telugu film about a farmer who fights a landlord over land and rides a bull, recent one"
#   is close to Rangasthalam, which is in the catalog.
# The replacements describe Coraline and Malleswari. Neither title appears in the catalog,
# and no catalog intro or plot mentions Coraline, buttons for eyes, or Malleswari.
