"""Small text statistics helpers."""


def moving_average(xs, k):
    """Return the list of averages of every window of k consecutive values (len(xs) - k + 1 of them)."""
    if k <= 0:
        raise ValueError("k must be positive")
    out = []
    for i in range(len(xs) - k):
        window = xs[i:i + k]
        out.append(sum(window) / k)
    return out


def word_frequencies(text):
    """Map each lower-cased word (letters and apostrophes only) to how often it occurs."""
    freq = {}
    for raw in text.split():
        word = "".join(c for c in raw.lower() if c.isalpha() or c == "'")
        if word:
            freq[word] = freq.get(word, 0) + 1
    return freq
