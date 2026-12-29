"""One adapter per LLM API (RFC 028 §6).

An adapter only translates: a request into the JSON that the API expects, and its answer
into stream events. The ``HttpTransport`` it receives owns the endpoint, the credentials,
the timeouts and the retries. Adapters never read the config and never print.
"""
