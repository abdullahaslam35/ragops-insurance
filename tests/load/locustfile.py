import random
from locust import HttpUser, between, task

SAMPLE_QUERIES = [
    "Does domestic air travel insurance cover flight delays?",
    "What are the exclusions under international travel insurance?",
    "What documents are required to submit a travel insurance claim?",
    "Does international travel insurance cover medical emergencies?",
    "What is the price of Bitcoin today?",
]


class RAGUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(5)
    def query_policy(self) -> None:
        query = random.choice(SAMPLE_QUERIES)
        with self.client.post(
            "/query",
            json={"query": query, "top_k": 5},
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")

    @task(1)
    def health_check(self) -> None:
        self.client.get("/health")
