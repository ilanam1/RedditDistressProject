import os
import time
from typing import List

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
    משתמש ב-www.reddit.com ובתגית החדשה shreddit-post.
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

        כרגע אוסף בעיקר פוסטים.
        בהמשך אפשר להרחיב לאיסוף תגובות מתוך כל פוסט.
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

            # מחכים שפוסטים יופיעו
            self.wait.until(
                EC.presence_of_element_located((By.TAG_NAME, "shreddit-post"))
            )

            time.sleep(3)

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

            posts = self.driver.find_elements(By.TAG_NAME, "shreddit-post")

            for index, post in enumerate(posts[:limit]):
                try:
                    title = post.get_attribute("post-title") or ""
                    author = post.get_attribute("author") or ""
                    post_url = post.get_attribute("permalink") or ""
                    subreddit_name = (
                        post.get_attribute("subreddit-prefixed-name")
                        or f"r/{subreddit}"
                    )
                    comments_count = post.get_attribute("comment-count") or "0"
                    score = post.get_attribute("score") or "0"

                    # אם הקישור יחסי - נהפוך אותו למלא
                    if post_url and post_url.startswith("/"):
                        post_url = f"https://www.reddit.com{post_url}"

                    # לפעמים אין title, אז נדלג
                    if not title.strip():
                        continue

                    reddit_item = RedditItem(
                        item_id=f"{subreddit}_{index}",
                        source_type="post",
                        subreddit=subreddit_name,
                        title=title,
                        text="",
                        score=self._safe_int(score),
                        num_comments=self._safe_int(comments_count),
                        permalink=post_url
                    )

                    posts_data.append(reddit_item)

                except Exception as e:
                    print(f"Error while parsing single Reddit post: {e}")

        except Exception as e:
            print(f"Error while scraping Reddit subreddit '{subreddit}': {e}")
            self._save_debug_screenshot(subreddit)

        return posts_data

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
        try:
            value = str(value).replace(",", "").strip()
            return int(value)
        except Exception:
            return 0

    def close(self):
        """
        סוגר את הדפדפן.
        חשוב כי ה-Controller קורא לפונקציה הזאת.
        """

        if self.driver:
            self.driver.quit()