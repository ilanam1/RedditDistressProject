from dataclasses import dataclass
from typing import Optional


@dataclass
class RedditItem:
    """
    מייצג פריט שנאסף מ-Reddit:
    או פוסט או תגובה.

    שדות חשובים לדאשבורד:
    - author: הכותב של הפוסט
    - post_created_at: זמן פרסום הפוסט ב-Reddit
    """

    item_id: str
    source_type: str  # post / comment
    subreddit: str
    title: str
    text: str
    score: int
    num_comments: int
    permalink: str
    author: str = "unknown"
    post_created_at: Optional[str] = None

    def full_text(self) -> str:
        """
        מחזיר טקסט מלא לחיזוי.
        בפוסט: כותרת + גוף הפוסט.
        בתגובה: כותרת הפוסט + גוף התגובה.
        """
        title_part = self.title if self.title else ""
        text_part = self.text if self.text else ""

        return f"{title_part} {text_part}".strip()