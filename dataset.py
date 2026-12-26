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
