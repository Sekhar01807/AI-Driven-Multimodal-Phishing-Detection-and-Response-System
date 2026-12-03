# Security & Operational Boundaries

## Implemented Safeguards
1. **No Live Network Crawling or Blocking:** Submitted URLs are analyzed lexically offline and are never fetched by the server. `SIMULATE_BLOCK` is strictly an offline policy simulation label.
2. **Upload Validation:**
   - HTML uploads limited to 2 MB, restricted to `.html`/`.htm`/`.txt`, checked for binary signatures/null bytes, and parsed statically with BeautifulSoup (no JS execution or HTML rendering in the UI).
   - Screenshot uploads limited to 10 MB, restricted to `.png`/`.jpg`/`.jpeg`/`.webp`, and decoded/verified with Pillow (`validate_image`).
3. **Controlled Storage & Path Safety:** Uploaded files and generated PDFs are stored under server-generated UUID filenames (`backend/storage/`) and resolved with strict parent-directory traversal checks.
4. **Input Validation & CORS:** URLs reject whitespace, control characters, oversized lengths (>2048), and non-HTTP/HTTPS schemes (`javascript:`, `data:`, `file:`). CORS is restricted to configured `CORS_ORIGINS`.
5. **Safe Error Handling & Request Tracing:** Every HTTP response carries `X-Request-ID`. Database errors return sanitized `503` responses without exposing tracebacks, secrets, or local filesystem paths.

## Known Limitations Before Public Production Deployment
- **No Built-in Authentication / RBAC:** Designed for local/internal research evaluation. Put behind an identity-aware proxy or add OAuth2/JWT middleware before exposing publicly.
- **No Distributed Rate Limiting:** Add reverse-proxy rate limiting (e.g., Nginx/Cloudflare) if exposed beyond localhost.
- **Uncalibrated Model Scores:** Test ECE is `15.01%`; displayed scores reflect research model outputs rather than calibrated real-world phishing probabilities.
- **No Automated Live Fetching:** Complete multimodal evaluation requires manually supplying HTML and screenshot files alongside the URL.
