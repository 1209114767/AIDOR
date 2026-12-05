# Verification (2026-12-05)

- Fresh Python 3.12 virtual environment: all `requirements.txt` dependencies installed successfully from the public Tsinghua PyPI mirror (the initial PyPI download stalled).
- `python tests/smoke_startup.py`: **10 checks passed** using the real Uvicorn HTTP server, a temporary configuration directory and temporary data directory. The test also verified server shutdown and temporary directory cleanup on Windows.
- Checks cover the OpenAPI schema, HTML root page, CSS/JS assets, configuration and tasks APIs, rejection of foreign Host/Origin/cross-site requests, and generated configuration with empty training credentials and synthetic object category.
- The child HTTP server was stopped after each check run. No training, inference, dataset upload or other external job was submitted.
- All 25 included Python files parse; both synthetic JSON examples parse.
- Pattern checks found no source workstation user path, private LAN IP, common API token format, or private-key block in intended source files. This is a bounded scan, not proof of all possible secrets or ownership.
- No interactive browser rendering or end-to-end labeling workflow was exercised. Remote model APIs, training APIs and video processing were not verified.
- There is no supplied source license. No license or ownership claim has been added.
- The omitted remote training backend and model weights are required only for their corresponding optional features. The UI and local API start without them.
- This remains a trusted single-user local workbench, not an authenticated public web service. The application intentionally permits the local operator to select filesystem paths and external API addresses.
