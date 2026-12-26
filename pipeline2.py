
import re
import time

from agents import writer_chain, critic_chain
from tools import web_search, scrape_url


def run_research_pipeline(topic: str) -> dict:

    state = {}

    def stage(message):
        print("\n" + "=" * 55, flush=True)
        print(message, flush=True)
        print("=" * 55, flush=True)

    # ---------------------------------
    # STEP 1: Web Search
    # ---------------------------------

    stage("STEP 1: SEARCHING THE WEB")

    start = time.time()

    search_results = web_search.invoke({
        "query": topic
    })

    state["search_results"] = search_results

    print("Search completed in:",
          round(time.time() - start, 2), "seconds")

    if not search_results.strip():
        raise ValueError("No search results found.")

    # ---------------------------------
    # STEP 2: Read Webpage
    # ---------------------------------

    stage("STEP 2: READING THE SOURCE")

    url_match = re.search(
        r"URL:\s*(https?://\S+)",
        search_results
    )

    if url_match:
        url = url_match.group(1).rstrip(".,)")
        start = time.time()

        scraped_content = scrape_url.invoke({
            "url": url
        })

        print("Scraping completed in:",
              round(time.time() - start, 2), "seconds")

    else:
        scraped_content = "No valid URL found."

    state["scraped_content"] = scraped_content

    # ---------------------------------
    # STEP 3: Writer Chain
    # ---------------------------------

    stage("STEP 3: WRITING THE REPORT")

    research = (
        f"SEARCH RESULTS:\n{search_results}\n\n"
        f"SCRAPED CONTENT:\n{scraped_content}"
    )

    start = time.time()

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research
    })

    print("Writing completed in:",
          round(time.time() - start, 2), "seconds")

    # ---------------------------------
    # STEP 4: Critic Chain
    # ---------------------------------

    stage("STEP 4: REVIEWING THE REPORT")

    start = time.time()

    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })

    print("Review completed in:",
          round(time.time() - start, 2), "seconds")

    stage("RESEARCH COMPLETED SUCCESSFULLY")

    return state


if __name__ == "__main__":

    topic = input("\nEnter a research topic: ")

    if topic.strip():
        results = run_research_pipeline(topic.strip())

        print("\nFINAL REPORT:\n")
        print(results["report"])
