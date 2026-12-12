"""Rate-limited, robots-aware crawler for public CoComply pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

USER_AGENT = "CoComplySLMResearchBot/1.0"
DEFAULT_SEEDS = ["https://cocomply.ai/", "https://support.cocomply.ai/"]
SKIP_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".pdf", ".zip", ".webp")


class RobotsPolicyError(RuntimeError):
    """Raised when a site's crawl policy cannot be verified."""


def canonical_url(url: str) -> str:
    parts = urlsplit(urldefrag(url)[0])
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", "", ""))


def page_content(html: str) -> tuple[str, str, list[str], list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for element in soup.select(
        "script, style, noscript, nav, header, footer, aside, form, "
        "[role='navigation'], [role='banner']"
    ):
        element.decompose()

    content = soup.select_one("article") or soup.select_one("main") or soup.body or soup
    headings = [
        re.sub(r"\s+", " ", h.get_text(" ", strip=True))
        for h in content.select("h1, h2, h3")
        if h.get_text(" ", strip=True)
    ]
    text = re.sub(r"\s+", " ", content.get_text(" ", strip=True)).strip()
    links = [
        urljoin("", link["href"])
        for link in soup.select("a[href]")
        if link["href"].startswith(("http://", "https://", "/"))
    ]
    return title, text, headings, links


class Crawler:
    def __init__(self, delay: float, max_pages: int, output: Path):
        self.delay = delay
        self.max_pages = max_pages
        self.output = output
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.robots: dict[str, RobotFileParser | None] = {}
        self.denied_hosts: set[str] = set()
        self.host_delay: dict[str, float] = {}
        self.seen_content: set[str] = set()

    def _robots_for(self, url: str) -> RobotFileParser | None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self.robots:
            return self.robots[origin]
        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser(robots_url)
        try:
            response = self.session.get(robots_url, timeout=20, allow_redirects=False)
            if response.status_code == 404:
                # RFC 9309 treats a 404 robots response as unavailable.
                self.robots[origin] = None
                self.host_delay[parts.netloc] = time.monotonic()
                return None
            if response.is_redirect:
                self.denied_hosts.add(origin)
                raise RobotsPolicyError(f"Refusing redirected crawl policy: {robots_url}")
            response.raise_for_status()
            parser.parse(response.text.splitlines())
            self.host_delay[parts.netloc] = time.monotonic()
        except requests.RequestException as exc:
            self.denied_hosts.add(origin)
            raise RobotsPolicyError(
                f"Could not verify crawl policy at {robots_url}: {exc}"
            ) from exc
        self.robots[origin] = parser
        return parser

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self.denied_hosts:
            return False
        parser = self._robots_for(url)
        return parser is None or parser.can_fetch(USER_AGENT, url)

    def _get(self, url: str) -> requests.Response | None:
        initial_host = urlsplit(url).netloc.lower()
        visited: set[str] = set()
        for _ in range(6):
            url = canonical_url(url)
            if url in visited or urlsplit(url).netloc.lower() != initial_host:
                return None
            visited.add(url)
            if not self._allowed(url):
                return None
            host = urlsplit(url).netloc
            parser = self._robots_for(url)
            crawl_delay = parser.crawl_delay(USER_AGENT) if parser else None
            interval = max(self.delay, float(crawl_delay or 0))
            wait = interval - (time.monotonic() - self.host_delay.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            response = self.session.get(url, timeout=30, allow_redirects=False)
            self.host_delay[host] = time.monotonic()
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "")
                try:
                    time.sleep(min(max(float(retry_after), self.delay), 60))
                except ValueError:
                    time.sleep(self.delay)
                return None
            if response.is_redirect:
                location = response.headers.get("Location")
                if not location:
                    return None
                target = urljoin(url, location)
                if urlsplit(target).netloc.lower() != initial_host:
                    print(f"Skipping off-host redirect: {url} -> {target}")
                    return None
                url = target
                continue
            response.raise_for_status()
            return response
        raise requests.TooManyRedirects(f"Too many same-host redirects while fetching {url}")

    def _sitemap_urls(self, seed: str) -> list[str]:
        origin = f"{urlsplit(seed).scheme}://{urlsplit(seed).netloc}"
        parser = self._robots_for(seed)
        sitemap_urls = parser.site_maps() if parser and parser.site_maps() else [f"{origin}/sitemap.xml"]
        found: list[str] = []
        pending = deque(sitemap_urls)
        visited: set[str] = set()
        while pending and len(visited) < 20:
            sitemap = pending.popleft()
            if canonical_url(sitemap) in visited:
                continue
            visited.add(canonical_url(sitemap))
            try:
                response = self._get(sitemap)
                if response is None:
                    continue
                root = ET.fromstring(response.content)
            except RobotsPolicyError as exc:
                print(f"Skipping sitemap {sitemap}: {exc}")
                break
            except (requests.RequestException, ET.ParseError):
                continue
            for loc in root.findall(".//{*}loc"):
                if not loc.text:
                    continue
                target = canonical_url(loc.text.strip())
                if urlsplit(target).netloc.lower() != urlsplit(seed).netloc.lower():
                    continue
                if root.tag.endswith("sitemapindex"):
                    pending.append(target)
                else:
                    found.append(target)
        return found

    def run(self, seeds: list[str]) -> int:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        seeds = list(dict.fromkeys(canonical_url(seed) for seed in seeds))
        queue: deque[str] = deque(seeds)
        sitemap_lists = []
        for seed in seeds:
            try:
                sitemap_lists.append(self._sitemap_urls(seed))
            except RobotsPolicyError as exc:
                print(f"Skipping sitemap for {seed}: {exc}")
                sitemap_lists.append([])
        for index in range(max((len(items) for items in sitemap_lists), default=0)):
            for urls in sitemap_lists:
                if index < len(urls):
                    queue.append(urls[index])
        seen_urls: set[str] = set()
        count = 0
        with self.output.open("w", encoding="utf-8") as out:
            while queue and count < self.max_pages:
                url = canonical_url(queue.popleft())
                host = urlsplit(url).netloc.lower()
                if url in seen_urls or not any(host == urlsplit(s).netloc.lower() for s in seeds):
                    continue
                seen_urls.add(url)
                if urlsplit(url).path.lower().endswith(SKIP_EXTENSIONS):
                    continue
                try:
                    response = self._get(url)
                except RobotsPolicyError as exc:
                    print(f"Skipping {url}: {exc}")
                    continue
                except requests.RequestException as exc:
                    print(f"Skipping {url}: {exc}")
                    continue
                if response is None or "text/html" not in response.headers.get("Content-Type", ""):
                    continue
                title, text, headings, links = page_content(response.text)
                if len(text.split()) < 40:
                    continue
                digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                if digest in self.seen_content:
                    continue
                self.seen_content.add(digest)
                out.write(json.dumps(
                    {"url": url, "title": title, "headings": headings, "text": text},
                    ensure_ascii=False,
                ) + "\n")
                count += 1
                print(f"[{count}/{self.max_pages}] {url}")
                origin_host = urlsplit(url).netloc.lower()
                for link in links:
                    absolute = canonical_url(urljoin(url, link))
                    if urlsplit(absolute).netloc.lower() == origin_host and absolute not in seen_urls:
                        queue.append(absolute)
        return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pages", type=int, default=300)
    parser.add_argument("--delay", type=float, default=1.5, help="Minimum seconds between requests per host")
    parser.add_argument("--output", type=Path, default=Path("data/raw/pages.jsonl"))
    parser.add_argument("--seed", action="append", dest="seeds")
    args = parser.parse_args()
    if args.delay < 1:
        parser.error("--delay must be at least one second")
    if args.max_pages < 1:
        parser.error("--max-pages must be positive")
    seeds = args.seeds or DEFAULT_SEEDS
    if args.max_pages < len(seeds):
        parser.error("--max-pages must be at least the number of seed sites")
    count = Crawler(args.delay, args.max_pages, args.output).run(seeds)
    print(f"Saved {count} unique pages to {args.output}")


if __name__ == "__main__":
    main()
