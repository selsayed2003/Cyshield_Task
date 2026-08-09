"""
Query router: exact-match lookup against id, title, genre metadata.
No similarity/vector math -- pure string/number matching.

Bugs fixed here, all found through real testing:
1. IDs with commas (e.g. "297,904") were being cut off at the comma.
2. Valid-looking but non-existent IDs (e.g. "523") were silently
   falling through to semantic search instead of being reported
   as not found.
3. Short genre names (e.g. "Adventure") matched as a false-positive
   substring inside unrelated semantic queries -- "find me a story
   about adventure and friendship" was wrongly routed to genre_filter.
   Fixed by requiring explicit genre-browsing phrasing before
   attempting a genre substring match.
"""

import re

GENRE_SIGNAL_PHRASES = ["genre", "stories in the", "in the genre"]


def route_query(query: str, id_to_title: dict, id_to_genre: dict):
    """
    Returns one of:
      {"mode": "id_lookup", "story_id": int, "found": bool}
      {"mode": "title_lookup", "story_id": int}
      {"mode": "genre_filter", "genre": str}
      {"mode": "semantic"}
    """
    q_lower = query.lower()

    # 1. ID lookup -- tolerates commas in the number (e.g. "297,904")
    id_match = re.search(r"\bid\s*#?\s*([\d,]+)\b", q_lower) or re.search(r"#([\d,]+)", q_lower)
    if id_match:
        story_id = int(id_match.group(1).replace(",", ""))
        return {
            "mode": "id_lookup",
            "story_id": story_id,
            "found": story_id in id_to_title,
        }

    # 2. Title lookup
    for story_id, title in id_to_title.items():
        if title.lower() in q_lower:
            return {"mode": "title_lookup", "story_id": story_id}

    # 3. Genre lookup -- only attempted if the query explicitly signals
    # genre-browsing intent, to avoid false positives on short genre
    # names that can appear naturally in unrelated sentences.
    if any(phrase in q_lower for phrase in GENRE_SIGNAL_PHRASES):
        for genre in sorted(set(id_to_genre.values()), key=len, reverse=True):
            if genre.lower() in q_lower:
                return {"mode": "genre_filter", "genre": genre}

    # 4. Fall through to hybrid retrieval
    return {"mode": "semantic"}