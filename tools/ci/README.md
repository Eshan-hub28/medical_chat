# DocPedia CI Boundary Checker

`check_boundaries.py` enforces code isolation across DocPedia's separate workstreams using [boundaries.json](./boundaries.json):

- **Chat services** (`services/api`, `services/orchestrator`, `services/tools`, `services/ingestion`) must never import `docpedia_scribe`.
- **Scribe** (`services/scribe`) must never import chat packages (`app`, `orchestrator`, `tools`, `ingestion`, or `services.<chat_dir>`).
- **Shared packages** (`packages/shared`) must never import either chat modules or `docpedia_scribe`.
- **Relative imports** (`from .x` / `from ..x`) must resolve inside the file's own top-level package.
- **Dynamic imports** (`importlib.import_module("<name>")` and `__import__("<name>")`) with string-constant module names are checked against the same forbidden module rules.
- **TypeScript CDK apps** (`infra/` vs `infra-scribe/`) must never import across workstreams.
- Every folder listed in `boundaries.json` must exist.

## Run locally

```powershell
services\api\.venv\Scripts\python.exe tools\ci\check_boundaries.py
services\api\.venv\Scripts\python.exe -m pytest tools\ci\tests -v
```

## Known limits

- **Bare submodule names relying on `sys.path` changes:** If code modifies `sys.path` at runtime to import a bare submodule name directly (bypassing its package prefix), the AST checker cannot infer the altered import root.
- **Dynamic imports from non-constant strings:** Calls such as `importlib.import_module(var_name)` or `__import__(expr)` where the first argument is not a string literal cannot be statically resolved.
- **Files copied by bundling commands:** Docker or CDK bundling shell steps that copy files directly into build output are outside Python/TypeScript import analysis (covered by stack and CI bundle checks instead).
