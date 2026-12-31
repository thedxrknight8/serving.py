import random


class PromptDataset:
    """Generate simple random prompts, reproducibly when a seed is supplied."""

    TOPICS = (
        "rainbows", "the ocean", "trees", "the moon", "bicycles", "computers",
        "robots", "music", "gardening", "space travel", "cats", "cooking",
        "books", "electricity", "mountains", "trains", "clouds", "photography",
    )
    TEMPLATES = (
        "Explain {topic} in one sentence.",
        "Tell me three interesting facts about {topic}.",
        "Write a short story about {topic}.",
        "What is something a beginner should know about {topic}?",
        "Describe {topic} to a young child using simple words.",
        "Give me a fun question and answer about {topic}.",
        "Write a short paragraph about why people find {topic} interesting.",
        "List five words related to {topic}.",
    )

    def __init__(self, seed: int | None = None):
        self.random = random.Random(seed)

    def generate(self, num_requests: int) -> list[str]:
        if num_requests < 0:
            raise ValueError("num_requests must be nonnegative")
        return [
            self.random.choice(self.TEMPLATES).format(topic=self.random.choice(self.TOPICS))
            for _ in range(num_requests)
        ]


# Qwen3 token IDs from here up are special tokens.
NUM_REGULAR_TOKENS = 151643


def random_token_prompts(num_requests: int, input_len: int, range_ratio: float,
                         seed: int) -> list[list[int]]:
    """Random token IDs with lengths uniform in input_len * [1 - r, 1 + r]."""
    rng = random.Random(seed)
    shortest = max(1, int(input_len * (1 - range_ratio)))
    longest = int(input_len * (1 + range_ratio))
    return [[rng.randrange(NUM_REGULAR_TOKENS) for _ in range(rng.randint(shortest, longest))]
            for _ in range(num_requests)]
