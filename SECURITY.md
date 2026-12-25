# Security

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting
("Report a vulnerability" on the Security tab of this repository).

This repository holds an inference engine, the scripts that build and start it, and documentation. The API server it starts
(vLLM's HTTP API server) listens on loopback without an API key: keep it on a
private network or put authentication in front of it, and run the server as an unprivileged user.
