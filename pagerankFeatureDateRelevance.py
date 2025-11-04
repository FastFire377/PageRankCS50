import os
import random
import re
import sys
from datetime import datetime

DAMPING = 0.85
SAMPLES = 10000
# Valor/Peso de Relevância ganha por dia
DECAY_RATE = 0.001

def get_links(corpus, page):
    """
    Retorna o conjunto de links de uma página, independentemente do formato do corpus.
    Compatível com a estrutura original do CS50 e com a versão com 'date relevance'.
    """
    links = corpus[page]
    if isinstance(links, dict):  # formato estendido com metadados
        return links.get("links", set())
    return links  # formato simples (apenas set)

def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    
    print("Corpus: ", corpus)
    # print("Probability per page:", transition_model(corpus, page, DAMPING))

    
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})\nSamplePageRank: {ranks}")

    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")

    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")

    fresh_ranks = apply_date_relevance(ranks, corpus)
    print(f"\nDate relevance took into consideration PageRank Results:")
    for page in sorted(fresh_ranks):
        print(f"  {page}: {fresh_ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Process all HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue

        with open(os.path.join(directory, filename), encoding="utf-8") as f:
            contents = f.read()
            # Extract links
            links = set(re.findall(r'<a\s+(?:[^>]*?)href="([^"]*)"', contents)) - {filename}
            # Extract meta date if exists
            date_match = re.search(r'<meta\s+name="date"\s+content="([\d-]+)"', contents)
            page_date = None
            if date_match:
                try:
                    page_date = datetime.fromisoformat(date_match.group(1))
                except ValueError:
                    pass

            pages[filename] = {
                "links": links,
                "date": page_date
            }

    # Filter only valid links within corpus
    all_pages = set(pages.keys())
    for filename, info in pages.items():
        info["links"] = set(link for link in info["links"] if link in all_pages)

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """

    prob_page = {}

    pages_keys = list(corpus.keys())

    if len(get_links(corpus, page)) == 0:
        # When the page has no links
        prob = 1 / len(corpus)
        for i in pages_keys:
            prob_page[i] = prob
    else:
        number_pages = len(pages_keys)
        links_on_page = get_links(corpus, page)
        prob_every_page = ( 1 - damping_factor) / number_pages

        for page_name in pages_keys:
            # { page : prob, page2 : prob2 }
            prob_page[page_name] = prob_every_page

            if page_name in links_on_page:
                prob_page[page_name] += (damping_factor / len(links_on_page) )

    return prob_page


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    pageRank = {page: 0 for page in corpus}

    pages = list(corpus.keys())

    current = random.choice(pages)
    pageRank[current] += 1

    # samples generation
    for i in range(n - 1):
        # transition_model of the random page
        probs = transition_model(corpus, current, damping_factor)
        
        population = list(probs.keys())
        weights = []

        for p in population:
            weights.append(probs[p]) 

        # Choosing next page with weights as the probability to each page
        current = random.choices(population, weights=weights, k=1)[0]
        pageRank[current] += 1

    # every page result divided by number of samples to get 1
    for page in pageRank:
        pageRank[page] = pageRank[page] / n

    return pageRank

def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence within 0.001.

    corpus: dict mapping page -> set(of linked pages)
    damping_factor: float
    """

    # Number of pages
    pages = list(corpus.keys())
    N = len(pages)

    # Initialize ranks to 1/N
    ranks = {page: 1 / N for page in pages}

    # Convergence threshold
    threshold = 0.001

    # Optional safety: max iterations to avoid infinite loops if something goes wrong
    max_iterations = 10000

    for iteration in range(max_iterations):
        new_ranks = {}
        # Compute new rank for each page
        for p in pages:
            # Base random-surfer contribution
            new_rank = (1 - damping_factor) / N

            # Sum contributions from all pages that link to p
            total = 0.0
            for q, q_data in corpus.items():
                q_links = get_links(corpus, q)
                # If q has no links, treat it as linking to all pages
                if not q_links:  # empty set
                    total += ranks[q] / N
                else:
                    # If q links to p, add q's share
                    if p in q_links:
                        total += ranks[q] / len(q_links)

            # Multiply the link-contribution by damping factor
            new_rank += damping_factor * total
            new_ranks[p] = new_rank

        # Check convergence: maximum absolute change across pages
        max_change = max(abs(new_ranks[p] - ranks[p]) for p in pages)

        # Replace old ranks with new ones for next iteration
        ranks = new_ranks

        # Stop if converged
        if max_change < threshold:
            break

    # Normalise ranks to ensure sum == 1 (defensive step against tiny float drift)
    total_sum = sum(ranks.values())
    if total_sum > 0:
        ranks = {p: ranks[p] / total_sum for p in pages}

    return ranks


def date_relevance(page_date, decay_rate):
    """
    Compute date relevance score based on how recent the page is.
    Newer pages get higher date relevance.
    decay_rate controls how fast date relevance decreases with time.
    """
    if not page_date:
        return 1  # assume neutral date relevance if no date
    days_old = (datetime.now() - page_date).days
    return pow(2.71828, -decay_rate * days_old)


def apply_date_relevance(ranks, corpus):
    """
    Returns a new PageRank dictionary adjusted by page date relevance.
    """
    fresh_ranks = {}
    for page, rank in ranks.items():
        date = corpus[page]["date"]
        f = date_relevance(date, DECAY_RATE)
        fresh_ranks[page] = rank * f

    # Normalize to sum to 1
    total = sum(fresh_ranks.values())
    if total > 0:
        for p in fresh_ranks:
            fresh_ranks[p] /= total
    return fresh_ranks


if __name__ == "__main__":
    main()