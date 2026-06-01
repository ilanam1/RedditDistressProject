import os
import time
import re
from typing import List, Dict, Optional

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

from models.reddit_item import RedditItem


class RedditSeleniumService:
    """
    איסוף פוסטים מ-Reddit בעזרת Selenium.

    גרסה משופרת:
    1. אוספת כותרת, קישור, subreddit, ניקוד ותגובות.
    2. מנסה לאסוף author כבר מעמוד הרשימה.
    3. נכנסת לכל פוסט בנפרד.
    4. מנסה לחלץ גוף פוסט מלא.
    5. מנסה לחלץ author אמיתי.
    6. מנסה לחלץ זמן פרסום אמיתי של הפוסט.
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self.driver = self._create_driver()
        self.wait = WebDriverWait(self.driver, 25)

    def _create_driver(self):
        options = webdriver.ChromeOptions()

        if self.headless:
            options.add_argument("--headless=new")

        options.add_argument("--start-maximized")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-blink-features=AutomationControlled")

        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )

        return driver

    def collect_posts_and_comments(
        self,
        subreddits: List[str],
        total_limit: int = 500,
        posts_per_subreddit: int = 100,
        comments_per_post: int = 0,
        delay_seconds: float = 2.0
    ) -> List[RedditItem]:
        """
        אוסף פוסטים מכמה subreddits.

        comments_per_post נשאר כפרמטר כדי לא לשבור את הלוגיקה הקיימת,
        אבל כרגע הוא לא בשימוש.
        """

        all_items: List[RedditItem] = []

        for subreddit in subreddits:
            if len(all_items) >= total_limit:
                break

            print(f"\nCollecting posts from r/{subreddit}...")

            remaining = total_limit - len(all_items)

            items = self.scrape_subreddit(
                subreddit=subreddit,
                limit=min(posts_per_subreddit, remaining),
                delay_seconds=delay_seconds
            )

            all_items.extend(items)

            print(f"Collected so far: {len(all_items)}/{total_limit}")

        return all_items[:total_limit]

    def scrape_subreddit(
        self,
        subreddit: str,
        limit: int = 10,
        delay_seconds: float = 2.0
    ) -> List[RedditItem]:
        """
        אוסף פוסטים ציבוריים מ-subreddit מסוים.
        """

        posts_data: List[RedditItem] = []

        try:
            url = f"https://www.reddit.com/r/{subreddit}/new/"
            self.driver.get(url)

            time.sleep(5)

            self._check_if_blocked()

            self.wait.until(
                EC.presence_of_element_located((By.TAG_NAME, "shreddit-post"))
            )

            time.sleep(3)

            self._scroll_until_enough_posts(
                limit=limit,
                delay_seconds=delay_seconds,
                subreddit=subreddit
            )

            posts_metadata = self._collect_posts_metadata(
                subreddit=subreddit,
                limit=limit
            )

            print(f"Found {len(posts_metadata)} post links in r/{subreddit}")

            for index, post_meta in enumerate(posts_metadata):
                try:
                    print(f"Reading post details {index + 1}/{len(posts_metadata)}...")

                    details = self._extract_post_details_from_page(
                        post_url=post_meta["permalink"],
                        title=post_meta["title"]
                    )

                    final_author = details.get("author") or post_meta.get("author") or "unknown"
                    final_created_at = details.get("post_created_at") or post_meta.get("post_created_at")
                    final_body = details.get("text") or post_meta.get("text") or ""

                    reddit_item = RedditItem(
                        item_id=f"{subreddit}_{index}",
                        source_type="post",
                        subreddit=post_meta["subreddit"],
                        title=post_meta["title"],
                        text=final_body,
                        score=post_meta["score"],
                        num_comments=post_meta["num_comments"],
                        permalink=post_meta["permalink"],
                        author=final_author,
                        post_created_at=final_created_at
                    )

                    posts_data.append(reddit_item)

                    time.sleep(1.2)

                except Exception as e:
                    print(f"Error while reading full post details: {e}")

                    reddit_item = RedditItem(
                        item_id=f"{subreddit}_{index}",
                        source_type="post",
                        subreddit=post_meta["subreddit"],
                        title=post_meta["title"],
                        text=post_meta.get("text", ""),
                        score=post_meta["score"],
                        num_comments=post_meta["num_comments"],
                        permalink=post_meta["permalink"],
                        author=post_meta.get("author", "unknown"),
                        post_created_at=post_meta.get("post_created_at")
                    )

                    posts_data.append(reddit_item)

        except Exception as e:
            print(f"Error while scraping Reddit subreddit '{subreddit}': {e}")
            self._save_debug_screenshot(subreddit)

        return posts_data

    def _scroll_until_enough_posts(
        self,
        limit: int,
        delay_seconds: float,
        subreddit: str
    ):
        """
        מבצע גלילה עד שיש מספיק פוסטים בעמוד או עד שמגיעים למקסימום ניסיונות.
        """

        last_count = 0
        scroll_attempts = 0
        max_scroll_attempts = 8

        while scroll_attempts < max_scroll_attempts:
            posts = self.driver.find_elements(By.TAG_NAME, "shreddit-post")

            print(f"Current loaded posts in r/{subreddit}: {len(posts)}")

            if len(posts) >= limit:
                break

            self.driver.execute_script(
                "window.scrollTo(0, document.body.scrollHeight);"
            )

            time.sleep(delay_seconds)

            new_posts = self.driver.find_elements(By.TAG_NAME, "shreddit-post")

            if len(new_posts) == last_count:
                scroll_attempts += 1
            else:
                scroll_attempts = 0

            last_count = len(new_posts)

    def _collect_posts_metadata(
        self,
        subreddit: str,
        limit: int
    ) -> List[Dict]:
        """
        אוסף metadata בסיסי מהעמוד הראשי.

        חשוב:
        לא שומרים WebElement עצמו כי אחרי מעבר עמוד הוא עלול להפוך ל-stale.
        לכן שומרים רק ערכים.
        """

        posts_metadata: List[Dict] = []

        posts = self.driver.find_elements(By.TAG_NAME, "shreddit-post")

        for index, post in enumerate(posts[:limit]):
            try:
                title = post.get_attribute("post-title") or ""
                post_url = post.get_attribute("permalink") or ""

                subreddit_name = (
                    post.get_attribute("subreddit-prefixed-name")
                    or f"r/{subreddit}"
                )

                comments_count = post.get_attribute("comment-count") or "0"
                score = post.get_attribute("score") or "0"

                author = self._extract_author_from_post_element(post)
                created_at = self._extract_created_at_from_post_element(post)
                body_preview = self._extract_body_preview_from_post_element(post, title)

                if post_url and post_url.startswith("/"):
                    post_url = f"https://www.reddit.com{post_url}"

                if not title.strip():
                    continue

                if not post_url.strip():
                    continue

                posts_metadata.append({
                    "title": self._clean_spaces(title),
                    "permalink": post_url,
                    "subreddit": subreddit_name,
                    "score": self._safe_int(score),
                    "num_comments": self._safe_int(comments_count),
                    "author": author,
                    "post_created_at": created_at,
                    "text": body_preview
                })

            except Exception as e:
                print(f"Error while parsing Reddit post metadata: {e}")

        return posts_metadata

    def _extract_post_details_from_page(
        self,
        post_url: str,
        title: str
    ) -> Dict:
        """
        נכנס לעמוד של פוסט ספציפי ומנסה לחלץ:
        - גוף הפוסט
        - author
        - זמן פרסום
        """

        self.driver.get(post_url)

        time.sleep(4)

        self._check_if_blocked()

        details = {
            "text": "",
            "author": "unknown",
            "post_created_at": None
        }

        post_element = None

        try:
            self.wait.until(
                EC.presence_of_element_located((By.TAG_NAME, "shreddit-post"))
            )

            post_element = self.driver.find_element(By.TAG_NAME, "shreddit-post")

        except Exception as e:
            print(f"Could not locate shreddit-post in post page: {e}")

        if post_element:
            details["author"] = self._extract_author_from_post_element(post_element)
            details["post_created_at"] = self._extract_created_at_from_post_element(post_element)

            body_from_element = self._extract_body_preview_from_post_element(post_element, title)
            if body_from_element:
                details["text"] = body_from_element

        # ניסיונות נוספים לחלץ author מתוך קישורים
        if not details["author"] or details["author"] == "unknown":
            details["author"] = self._extract_author_from_page_links()

        # ניסיונות נוספים לחלץ זמן מתוך time tags
        if not details["post_created_at"]:
            details["post_created_at"] = self._extract_created_at_from_time_tags()

        # ניסיונות נוספים לחלץ גוף פוסט מתוך selectors
        if not details["text"]:
            details["text"] = self._extract_body_from_page_selectors(title)

        return details

    def _extract_author_from_post_element(self, post_element) -> str:
        """
        מנסה לחלץ author מתוך shreddit-post.

        Reddit משנה attributes לעיתים קרובות,
        לכן נבדוק כמה אפשרויות.
        """

        possible_attributes = [
            "author",
            "post-author",
            "author-name",
            "username"
        ]

        for attr in possible_attributes:
            try:
                value = post_element.get_attribute(attr)
                value = self._clean_author(value)

                if value and value != "unknown":
                    return value
            except Exception:
                continue

        # ניסיון מתוך קישורים שנמצאים בתוך האלמנט
        try:
            links = post_element.find_elements(By.CSS_SELECTOR, "a[href*='/user/'], a[href*='/u/']")

            for link in links:
                href = link.get_attribute("href") or ""
                text = link.text or ""

                author = self._extract_author_from_href_or_text(href, text)

                if author != "unknown":
                    return author

        except Exception:
            pass

        return "unknown"

    def _extract_author_from_page_links(self) -> str:
        """
        fallback לחילוץ author מתוך כל הקישורים בעמוד הפוסט.
        """

        try:
            links = self.driver.find_elements(By.CSS_SELECTOR, "a[href*='/user/'], a[href*='/u/']")

            for link in links:
                href = link.get_attribute("href") or ""
                text = link.text or ""

                author = self._extract_author_from_href_or_text(href, text)

                if author != "unknown":
                    return author

        except Exception:
            pass

        return "unknown"

    @staticmethod
    def _extract_author_from_href_or_text(href: str, text: str) -> str:
        """
        מחלץ שם משתמש מתוך href או text.

        דוגמאות:
        https://www.reddit.com/user/some_user/
        https://www.reddit.com/u/some_user/
        u/some_user
        """

        href = str(href)
        text = str(text).strip()

        patterns = [
            r"/user/([^/?#]+)/?",
            r"/u/([^/?#]+)/?"
        ]

        for pattern in patterns:
            match = re.search(pattern, href)

            if match:
                return RedditSeleniumService._clean_author(match.group(1))

        if text.startswith("u/"):
            return RedditSeleniumService._clean_author(text.replace("u/", "", 1))

        if text and len(text) <= 40:
            cleaned = RedditSeleniumService._clean_author(text)

            if cleaned != "unknown":
                return cleaned

        return "unknown"

    @staticmethod
    def _clean_author(value: Optional[str]) -> str:
        """
        ניקוי שם משתמש.
        """

        if not value:
            return "unknown"

        value = str(value).strip()

        value = value.replace("u/", "")
        value = value.replace("Posted by", "")
        value = value.replace("User avatar", "")
        value = value.strip()

        value = re.sub(r"\s+", " ", value)

        invalid_values = {
            "",
            "[deleted]",
            "deleted",
            "auto moderator",
            "automoderator",
            "unknown",
            "none",
            "null"
        }

        if value.lower() in invalid_values:
            return "unknown"

        # אם הטקסט ארוך מדי כנראה זה לא author אלא טקסט UI
        if len(value) > 40:
            return "unknown"

        return value

    def _extract_created_at_from_post_element(self, post_element) -> Optional[str]:
        """
        מנסה לחלץ זמן פרסום מתוך shreddit-post.

        Reddit לפעמים שומר זמן ב-created-timestamp,
        ולפעמים רק בתגית time.
        """

        possible_attributes = [
            "created-timestamp",
            "created_timestamp",
            "created",
            "post-created",
            "datetime"
        ]

        for attr in possible_attributes:
            try:
                value = post_element.get_attribute(attr)

                parsed = self._normalize_datetime(value)

                if parsed:
                    return parsed

            except Exception:
                continue

        # ניסיון למצוא time בתוך האלמנט
        try:
            time_elements = post_element.find_elements(By.CSS_SELECTOR, "time")

            for time_element in time_elements:
                value = (
                    time_element.get_attribute("datetime")
                    or time_element.get_attribute("title")
                    or time_element.text
                )

                parsed = self._normalize_datetime(value)

                if parsed:
                    return parsed

        except Exception:
            pass

        return None

    def _extract_created_at_from_time_tags(self) -> Optional[str]:
        """
        fallback מתוך כל תגיות time בעמוד.
        """

        try:
            time_elements = self.driver.find_elements(By.CSS_SELECTOR, "time")

            for time_element in time_elements:
                value = (
                    time_element.get_attribute("datetime")
                    or time_element.get_attribute("title")
                    or time_element.text
                )

                parsed = self._normalize_datetime(value)

                if parsed:
                    return parsed

        except Exception:
            pass

        return None

    @staticmethod
    def _normalize_datetime(value: Optional[str]) -> Optional[str]:
        """
        מנרמל זמן לפורמט שאפשר לשמור ב-CSV.

        מטפל ב:
        - ISO datetime
        - Unix timestamp בשניות
        - Unix timestamp במילישניות
        """

        if not value:
            return None

        value = str(value).strip()

        if not value:
            return None

        # ISO timestamp
        if "T" in value and ("Z" in value or "+" in value or "-" in value):
            return value

        # Unix timestamp
        try:
            numeric_value = float(value)

            # milliseconds
            if numeric_value > 10_000_000_000:
                numeric_value = numeric_value / 1000

            import datetime
            dt = datetime.datetime.utcfromtimestamp(numeric_value)
            return dt.isoformat() + "Z"

        except Exception:
            pass

        return None

    def _extract_body_preview_from_post_element(self, post_element, title: str) -> str:
        """
        מנסה לחלץ גוף פוסט מתוך האלמנט.
        """

        body_candidates = []

        possible_attributes = [
            "post-content",
            "text-content",
            "content",
            "body"
        ]

        for attr in possible_attributes:
            try:
                value = post_element.get_attribute(attr)

                if value and value.strip():
                    body_candidates.append(value)

            except Exception:
                continue

        try:
            element_text = post_element.text or ""

            if element_text.strip():
                body_candidates.append(element_text)

        except Exception:
            pass

        cleaned_candidates = []

        for candidate in body_candidates:
            cleaned = self._clean_post_body(candidate, title)

            if cleaned and len(cleaned) >= 10:
                cleaned_candidates.append(cleaned)

        if not cleaned_candidates:
            return ""

        return max(cleaned_candidates, key=len)

    def _extract_body_from_page_selectors(self, title: str) -> str:
        """
        fallback לחילוץ גוף פוסט מתוך selectors נפוצים.
        """

        body_candidates = []

        possible_selectors = [
            "[slot='text-body']",
            "div[slot='text-body']",
            "div[data-testid='post-content']",
            "div[data-click-id='text']",
            "div.md",
            "div.RichTextJSON-root",
            "div[id*='post-content']",
            "p"
        ]

        for selector in possible_selectors:
            try:
                elements = self.driver.find_elements(By.CSS_SELECTOR, selector)

                for element in elements:
                    value = element.text or ""

                    if value.strip():
                        body_candidates.append(value)

            except Exception:
                continue

        cleaned_candidates = []

        for candidate in body_candidates:
            cleaned = self._clean_post_body(candidate, title)

            if cleaned and len(cleaned) >= 10:
                cleaned_candidates.append(cleaned)

        if not cleaned_candidates:
            return ""

        return max(cleaned_candidates, key=len)

    @staticmethod
    def _clean_post_body(text: str, title: str = "") -> str:
        """
        ניקוי גוף הפוסט.
        """

        text = str(text)

        text = text.replace("\n", " ")
        text = text.replace("\t", " ")

        text = re.sub(r"\s+", " ", text).strip()

        if title:
            text = text.replace(title, " ").strip()

        noise_phrases = [
            "Log In",
            "Open menu",
            "Expand user menu",
            "Go to Reddit Home",
            "Get app",
            "Sort by:",
            "Best",
            "Top",
            "New",
            "Controversial",
            "Old",
            "Q&A",
            "Add a Comment",
            "Be the first to comment",
            "View community ranking",
            "Reddit and its partners use cookies",
            "Skip to main content",
            "Skip to navigation",
            "Create account",
            "Log in"
        ]

        for phrase in noise_phrases:
            text = text.replace(phrase, " ")

        text = re.sub(r"\s+", " ", text).strip()

        return text

    @staticmethod
    def _clean_spaces(text: str) -> str:
        text = str(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _check_if_blocked(self):
        """
        בודק האם Reddit החזיר דף חסימה במקום הדף האמיתי.
        """

        page_source = self.driver.page_source.lower()

        blocked_indicators = [
            "you've been blocked by network security",
            "blocked by network security",
            "whoa there, pardner",
            "too many requests"
        ]

        for indicator in blocked_indicators:
            if indicator in page_source:
                raise Exception(
                    "Reddit blocked the Selenium browser. "
                    "Try again later, use fewer requests, or use a CSV/API approach."
                )

    def _save_debug_screenshot(self, subreddit: str):
        """
        שומר צילום מסך במקרה שיש שגיאה, כדי שתוכל לראות מה הדפדפן רואה.
        """

        try:
            os.makedirs("debug", exist_ok=True)
            path = f"debug/reddit_error_{subreddit}.png"
            self.driver.save_screenshot(path)
            print(f"Debug screenshot saved to: {path}")
        except Exception as e:
            print(f"Could not save debug screenshot: {e}")

    @staticmethod
    def _safe_int(value) -> int:
        """
        המרה בטוחה למספר.

        Reddit לפעמים מחזיר:
        1.2k
        5k
        Vote
        None
        """

        try:
            value = str(value).replace(",", "").strip().lower()

            if value in ["", "none", "vote"]:
                return 0

            if value.endswith("k"):
                return int(float(value[:-1]) * 1000)

            if value.endswith("m"):
                return int(float(value[:-1]) * 1000000)

            return int(float(value))

        except Exception:
            return 0

    def close(self):
        """
        סוגר את הדפדפן.
        """

        if self.driver:
            self.driver.quit()