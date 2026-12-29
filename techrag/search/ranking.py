"""Fuse short lists without comparing raw scores from different models."""


def reciprocal(order):
    # Offset 2 gives the head more influence than the long tail in a 20-item list.
    return {url: 1 / (2 + i) for i, url in enumerate(order, 1)}


def rerank(base, neighbors, scores):
    """Keep up to three original links in the first five, but let them change places."""
    urls = list(scores[0])
    prior = reciprocal(base)
    dense = [reciprocal(order) for order in neighbors]
    cross = [reciprocal(sorted(urls, key=lambda u: -values[u])) for values in scores]

    def weight(url):
        documents = sum(d.get(url, 0) for d in dense) / len(dense)
        pairs = sum(d[url] for d in cross) / len(cross)
        return prior.get(url, 0) + pairs + 0.35 * documents

    # Fill remaining slots using the strongest cross-encoder matches, even
    # when only one retriever discovered a page. No boost for duplicate URLs.
    combined = {url: sum(s[url] for s in scores) / len(scores) for url in urls}
    top = set(base[:3])
    for url in sorted(urls, key=lambda u: -combined[u]):
        if len(top) >= 5:
            break
        top.add(url)
    order = sorted(urls, key=lambda u: (u not in top, -weight(u)))
    return order, combined
