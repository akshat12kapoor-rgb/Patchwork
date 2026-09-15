# Upload guide

The upload client will retry on timeout. Configure the retry ceiling with
`RetryPolicy(ceiling=...)`. Uploads that hang are usually a slow connection.
