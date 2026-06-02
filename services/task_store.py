"""
ניהול רשימת משימות מתמשכת לדאשבורד.
שומר לקובץ JSON כך שהרשימה נשארת בין הפעלות.
שכבת לוגיקה בלבד — לא נוגעת ב-Streamlit/תצוגה.

מבנה משימה:
{
    "post_id": str,              # מזהה ייחודי לפוסט (permalink או id)
    "title": str,
    "author": str,
    "subreddit": str,
    "predicted_type": str,
    "risk_level": str,
    "distress_probability": float,
    "urgency_score": float,
    "permalink": str,
    "added_at": str,             # ISO timestamp של מתי הועבר לטיפול
    "status": str,              # "pending" | "in_progress" | "handled"
    "note": str                 # הערה חופשית של הבודק
}
"""
import json
import os
from datetime import datetime, timezone

DEFAULT_PATH = "triage_tasks.json"
VALID_STATUSES = ("pending", "in_progress", "handled")


class TaskStore:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        self._tasks = self._load()

    # ---------- טעינה ושמירה ----------
    def _load(self):
        if not os.path.exists(self.path):
            return []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            # קובץ פגום — לא מאבדים את האפליקציה, מתחילים נקי
            return []

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._tasks, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)  # כתיבה אטומית — לא משאיר קובץ חצי-כתוב

    # ---------- פעולות ----------
    def all(self):
        return list(self._tasks)

    def has(self, post_id: str) -> bool:
        return any(t["post_id"] == post_id for t in self._tasks)

    def add(self, post: dict) -> bool:
        """
        מוסיף פוסט לרשימת הטיפול. מחזיר False אם כבר קיים (מונע כפילויות).
        מקבל dict של שורת פוסט (כמו בתור הדחיפות).
        """
        post_id = str(post.get("permalink") or post.get("post_id") or post.get("title", ""))
        if not post_id or self.has(post_id):
            return False

        self._tasks.append({
            "post_id": post_id,
            "title": post.get("title", ""),
            "author": post.get("author", "unknown"),
            "subreddit": post.get("subreddit", ""),
            "predicted_type": post.get("predicted_type", ""),
            "risk_level": post.get("risk_level", ""),
            "distress_probability": float(post.get("distress_probability", 0) or 0),
            "urgency_score": float(post.get("urgency_score", 0) or 0),
            "permalink": post.get("permalink", ""),
            "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "pending",
            "note": "",
        })
        self._save()
        return True

    def set_status(self, post_id: str, status: str):
        if status not in VALID_STATUSES:
            raise ValueError(f"status חייב להיות אחד מ-{VALID_STATUSES}")
        for t in self._tasks:
            if t["post_id"] == post_id:
                t["status"] = status
                self._save()
                return True
        return False

    def set_note(self, post_id: str, note: str):
        for t in self._tasks:
            if t["post_id"] == post_id:
                t["note"] = note
                self._save()
                return True
        return False

    def remove(self, post_id: str):
        before = len(self._tasks)
        self._tasks = [t for t in self._tasks if t["post_id"] != post_id]
        if len(self._tasks) != before:
            self._save()
            return True
        return False

    def counts(self):
        """ספירה לפי סטטוס — שימושי ל-KPI."""
        c = {s: 0 for s in VALID_STATUSES}
        for t in self._tasks:
            c[t.get("status", "pending")] = c.get(t.get("status", "pending"), 0) + 1
        c["total"] = len(self._tasks)
        return c


if __name__ == "__main__":
    # בדיקה מהירה
    store = TaskStore("/tmp/_test_tasks.json")
    print("added:", store.add({
        "title": "test post", "author": "u1", "subreddit": "test",
        "permalink": "https://reddit.com/x", "urgency_score": 80,
        "distress_probability": 0.9, "risk_level": "high", "predicted_type": "depression"
    }))
    print("duplicate add:", store.add({"permalink": "https://reddit.com/x", "title": "test post"}))
    print("counts:", store.counts())
    store.set_status("https://reddit.com/x", "handled")
    print("after handle:", store.counts())
    os.remove("/tmp/_test_tasks.json")