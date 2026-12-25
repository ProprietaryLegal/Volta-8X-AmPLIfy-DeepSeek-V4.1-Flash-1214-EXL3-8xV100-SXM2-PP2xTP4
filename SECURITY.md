# Security

Please do not describe a security problem in a public issue. Open an issue that says only that you have found one, or write to PLI Labs
through [proprietarylegal.ai](https://proprietarylegal.ai/labs.html), and we will name a private way to send the details.

This repository holds an inference engine, the scripts that build and start it, and documentation. The API server it starts
(vLLM's HTTP API server) listens on loopback without an API key: keep it on a
private network or put authentication in front of it, and run the server as an unprivileged user.
