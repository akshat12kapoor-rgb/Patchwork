from src.upload.retry import RetryPolicy


class UploadSession:
    def __init__(self):
        self.policy = RetryPolicy()

    def send(self, payload):
        return len(payload)
