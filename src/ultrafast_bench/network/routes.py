"""Model and native-research routes shared by Docker and Modal."""
from urllib.parse import urlsplit


def model_routes(hosts, bases, agent=None):
    routes = []
    def add(base, paths, kind="inference", methods=("POST",)):
        url = urlsplit(base)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query:
            raise ValueError("invalid trusted model endpoint")
        routes.append(dict(host=url.hostname, port=url.port or (443 if url.scheme == "https" else 80),
                           scheme=url.scheme, paths=[url.path.rstrip("/") + p for p in paths],
                           methods=list(methods), kind=kind))
    for base in bases:
        add(base, ["/messages", "/messages/count_tokens", "/chat/completions", "/responses", "/responses/compact"])
        if not urlsplit(base).path.rstrip("/").endswith(("/v1", "/v3")):
            add(base.rstrip("/") + "/v1", ["/messages", "/messages/count_tokens", "/chat/completions", "/responses"])
        add(base, ["/models"], "metadata", ("GET",))
    for host in hosts:
        if host == "api.anthropic.com":
            add("https://api.anthropic.com/v1", ["/messages", "/messages/count_tokens"])
        elif host == "api.openai.com":
            add("https://api.openai.com/v1", ["/responses", "/responses/compact", "/chat/completions"])
            add("https://api.openai.com/v1", ["/models"], "metadata", ("GET",))
        elif host == "chatgpt.com":
            add("https://chatgpt.com/backend-api/codex", ["/responses", "/responses/compact"])
            add("https://chatgpt.com/backend-api/codex", ["/models"], "metadata", ("GET",))
            # Native research tools use separate requests. Inspect their arguments/results;
            # do not remove tools from the harness to implement a source restriction.
            add("https://chatgpt.com/backend-api/ps", ["/mcp"], "research", ("POST", "GET", "DELETE"))
            add("https://chatgpt.com/backend-api/codex", ["/alpha/search"], "research")
            add("https://chatgpt.com/backend-api/ps", ["/plugins/installed", "/plugins/tooling-state/turtle",
                                                     "/plugins/suggested/codex"], "metadata", ("GET", "POST"))
            add("https://chatgpt.com/backend-api/wham", ["/usage", "/accounts/check", "/settings/user"],
                "metadata", ("GET",))
        elif host == "auth.openai.com":
            add("https://auth.openai.com", ["/oauth/token"], "auth")
        elif host in ("daily-cloudcode-pa.googleapis.com", "cloudcode-pa.googleapis.com"):
            add("https://" + host, ["/v1internal:generateContent", "/v1internal:streamGenerateContent",
                                   "/v1internal:countTokens"])
            add("https://" + host, ["/v1internal:loadCodeAssist", "/v1internal:fetchAvailableModels",
                                   "/v1internal:fetchUserInfo"], "metadata")
        elif host == "oauth2.googleapis.com":
            add("https://oauth2.googleapis.com", ["/token"], "auth")
        elif host == "accounts.google.com":
            add("https://accounts.google.com", ["/o/oauth2/token"], "auth")
        elif host == "www.googleapis.com":
            add("https://www.googleapis.com", ["/oauth2/v2/userinfo"], "metadata", ("GET",))
        elif host == "people.googleapis.com":
            add("https://people.googleapis.com", ["/v1/people/me"], "metadata", ("GET",))
        # Host flags are no longer a blanket grant. Unrecognized hosts have no permitted routes.
    return routes
