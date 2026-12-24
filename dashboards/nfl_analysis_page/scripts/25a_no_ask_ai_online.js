/* The public site has no "Ask AI" (its server answers "not found"), so the box is hidden there. It stays on this computer. */
if (CLOUD) fetch("/api/ask").then(reply => { if (reply.status === 404) $("ask").hidden = true; }).catch(() => {});
