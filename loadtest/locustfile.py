import os

from locust import HttpUser, between, task


class GatewayUser(HttpUser):
    wait_time = between(0.05, 0.5)

    def on_start(self):
        self.client.headers.update({
            "Authorization": f"Bearer {os.getenv('GATEWAY_API_KEY', 'dev-key-change-me')}",
            "X-Cache-Control": "no-cache",
        })

    @task
    def chat_completion(self):
        self.client.post(
            "/v1/chat/completions",
            json={"model": "auto", "temperature": 0, "messages": [
                {"role": "user", "content": "What is the return policy for an online order?"}
            ]},
            name="/v1/chat/completions",
        )
