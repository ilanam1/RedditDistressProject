from dataclasses import dataclass


@dataclass
class RedditItem:
    """
    מייצג פריט שנאסף מ-Reddit:
    או פוסט או תגובה.
    """

    item_id: str
    source_type: str  # post / comment
    subreddit: str
    title: str
    text: str
    score: int
    num_comments: int
    permalink: str

    def full_text(self) -> str:
        """
        מחזיר טקסט מלא לחיזוי.
        בפוסט: כותרת + גוף הפוסט.
        בתגובה: כותרת הפוסט + גוף התגובה.
        """
        title_part = self.title if self.title else ""
        text_part = self.text if self.text else ""
        return f"{title_part} {text_part}".strip()